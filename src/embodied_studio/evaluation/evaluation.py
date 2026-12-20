"""Shared CLI/Python entry for saved Embodied Studio task evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlparse
import uuid

from embodied_studio.evaluation.records.evaluation_records import validate_episode_records
from embodied_studio.evaluation.records.evaluation_results import (
    default_results_root,
    persist_run,
    read_json,
    run_directory,
)
from embodied_studio.policies.selection import DESKTOP_ROUTE, route_for, validate_route
from embodied_studio.resources.paths import resource_root, runtime_root
from embodied_studio.resources.runtime.deployment import HOST, MODEL_SERVICE_PORT

ROOT = resource_root()
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
# A registry selector or a catalogue's exact model ID (provider namespaces, versions and tags included).
MODEL_ID = r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,255}"


def _bundles_assets(value):
    """A local task archive that carries its own shared assets (a collection package carries none)."""
    import zipfile

    path = Path(value)
    if urlparse(str(value)).scheme or not path.is_file() or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(name.startswith(("assets/", "resources/")) for name in archive.namelist())


def service_endpoint(value):
    """Validate a user-selected model-service address without changing execution rules."""
    parsed = urlparse(value) if isinstance(value, str) else None
    if (
        parsed is None
        or parsed.scheme not in ("ws", "wss")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or any(c.isspace() for c in value)
    ):
        raise ValueError("Policy service must be a WebSocket URL without embedded credentials")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("Policy service port must be between 1 and 65535")
    return parsed


@dataclass(frozen=True)
class EvaluationConfig:
    schema_version: int = 1
    tasks: tuple[str, ...] = ()
    env_config: str = "arx_x5"
    seed: int = 0
    episodes: int = 1
    policy_host: str = HOST
    policy_port: int = MODEL_SERVICE_PORT
    sim_python: str = "python"
    policy_python: str = "python"
    sim_gpu: str = "0"
    headless: bool = True
    policy_config: str | None = None
    task_package: str | None = None
    task_cache: str | None = None
    assets_root: str | None = None
    vlm_model: str | None = None
    # The client family of vlm_model, as its connection's catalogue states it.
    vlm_model_family: str | None = None
    vlm_effort: str | None = None
    vlm_compaction: dict | None = None
    vlm_planning_mode: str | None = None
    vlm_connection: str | None = None
    vlm_provider: str | None = None
    vlm_allow_give_up: bool = False
    vlm_endpoint: str | None = None
    vlm_route: str = "auto"
    results_root: str | None = None

    def __post_init__(self):
        if self.vlm_compaction is not None:
            from embodied_studio.models.session.compaction import validate_compaction

            object.__setattr__(self, "vlm_compaction", validate_compaction(self.vlm_compaction))
        for key in ("task_package", "assets_root", "task_cache", "policy_config"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, str) or not value.strip() or "\x00" in value):
                raise ValueError(f"{key} must be a nonempty path or null")
        # Resolve archives before route selection; GUI jobs and the CLI construct
        # this configuration and then use the same evaluator.
        if self.task_package is not None:
            from embodied_studio.tasks.packages.package_input import fetched_archive, resolve_task_input

            package_path = Path(self.task_package)
            if (
                urlparse(self.task_package).scheme
                or package_path.is_file()
                or (package_path / "task/task.json").is_file()
                or fetched_archive(package_path) is not None
            ):
                resolved = resolve_task_input(self.task_package, assets_root=self.assets_root, cache=self.task_cache)
                object.__setattr__(self, "task_package", resolved["package"])
                object.__setattr__(self, "assets_root", resolved["assets_root"])
        if self.task_package and (Path(self.task_package) / "task.json").is_file():
            from embodied_studio.simulation.simulation_profiles import package_profile

            package_profile(self.task_package)
        if self.vlm_route == "auto":
            route = DESKTOP_ROUTE
            if self.task_package and (Path(self.task_package) / "task.json").is_file():
                from embodied_studio.policies.selection import inspect_requirements

                requirements = inspect_requirements(self.task_package)
                route = route_for([robot["preset"] for robot in requirements["robots"]])
                object.__setattr__(self, "env_config", requirements["environment"])
            object.__setattr__(self, "vlm_route", route)
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version must be 1")
        if not isinstance(self.tasks, list | tuple):
            raise ValueError("tasks must be a list")
        object.__setattr__(self, "tasks", tuple(self.tasks))
        for name in (*self.tasks, self.env_config):
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise ValueError(f"Invalid task or environment name: {name!r}")
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError("Duplicate tasks are not allowed; use episodes for repeated trials")
        for key in ("episodes", "policy_port"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.policy_port > 65535:
            raise ValueError("policy_port must be <= 65535")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.headless) is not bool:
            raise ValueError("headless must be boolean")
        for key in ("policy_host", "sim_python", "policy_python", "sim_gpu"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise ValueError(f"{key} must be a nonempty string")
        if not self.sim_gpu.isdigit():
            raise ValueError("sim_gpu must name one GPU index")
        if self.results_root is not None and (
            not isinstance(self.results_root, str)
            or "\x00" in self.results_root
            or not Path(self.results_root).is_absolute()
        ):
            raise ValueError("results_root must be an absolute output directory or null")

        from embodied_studio.models.connections import validate_identity

        validate_identity(self.vlm_connection, self.vlm_provider)
        for key in ("vlm_model", "vlm_effort", "vlm_connection", "vlm_provider"):
            value = getattr(self, key)
            if value is not None:
                # Catalogue IDs may carry a version or tag, e.g. anthropic.claude-x-v1:0.
                pattern = MODEL_ID if key == "vlm_model" else r"[A-Za-z0-9_.-]+"
                if not isinstance(value, str) or not re.fullmatch(pattern, value):
                    raise ValueError(f"Invalid {key}")
        if self.vlm_model_family is not None:
            from embodied_studio.models.providers.selection import ADAPTERS

            if self.vlm_model_family not in ADAPTERS or self.vlm_model is None:
                raise ValueError(
                    "vlm_model_family names the client family of a selected vlm_model: " + ", ".join(ADAPTERS)
                )
        if self.vlm_planning_mode is not None:
            from embodied_studio.policies.planning.motion_backend import validate_mode

            validate_mode(self.vlm_planning_mode)
        if type(self.vlm_allow_give_up) is not bool:
            raise ValueError("vlm_allow_give_up must be boolean")
        if self.vlm_endpoint is not None:
            service_endpoint(self.vlm_endpoint)
        validate_route(self.vlm_route)

    def resolved_policy_settings(self, *, bind_task=True, require_connection=True):
        """The policy settings of this evaluation.

        Without ``require_connection``, settings that name no connection stay unbound (a model service
        started without a default connection; each request then names its own).
        """
        from embodied_studio.models.client_settings import remote_client
        from embodied_studio.models.service.settings import bind_model_route
        from embodied_studio.policies.decisions.vlm import read_settings, validate_settings

        if self.policy_config:
            settings = read_settings(self.policy_config)
        elif self.vlm_model:
            from embodied_studio.models.service.settings import build_settings

            settings = build_settings(
                self.vlm_model,
                effort=self.vlm_effort,
                connection=self.vlm_connection,
                provider=self.vlm_provider,
                endpoint=self.vlm_endpoint,
                family=self.vlm_model_family,
            )
        else:
            raise ValueError("Select an MLLM model or provide a policy_config")
        # The endpoint and route come first: the family adapter validates them together.
        if self.vlm_endpoint is not None:
            settings = remote_client({**settings, "endpoint": self.vlm_endpoint})
        if self.vlm_connection is not None:
            settings["connection"] = self.vlm_connection
            if self.vlm_provider is not None:
                settings["provider"] = self.vlm_provider
            elif self.policy_config:
                # Bound below on this host, or by the remote model service on its own.
                settings.pop("provider", None)
        elif self.vlm_provider is not None:
            settings["provider"] = self.vlm_provider
        if self.vlm_model is not None:
            from embodied_studio.models.providers.registry import validate_model_selection
            from embodied_studio.models.providers.selection import model_family
            from embodied_studio.models.service.settings import route_model_family

            # The catalogue's family, else the one the selected connection determines for this ID.
            family = self.vlm_model_family or route_model_family(settings, self.vlm_model)
            if family or "/" in self.vlm_model or model_family(self.vlm_model) or not self.policy_config:
                from embodied_studio.models.service.settings import rebind_model_settings

                choice = validate_model_selection(
                    self.vlm_model,
                    self.vlm_effort or settings.get("effort"),
                    provider=settings.get("provider"),
                    family=family,
                )
                settings = rebind_model_settings(settings, choice)
            else:
                # A Codex host catalog can list IDs without a family prefix; keep them verbatim.
                settings["model"] = self.vlm_model
        if self.vlm_effort is not None:
            settings["effort"] = self.vlm_effort
        settings = validate_settings(
            bind_model_route(settings, require_connection=require_connection), require_connection=require_connection
        )
        from embodied_studio.policies.planning.motion_backend import resolve_mode

        settings["planning_mode"] = resolve_mode(self, settings)
        if self.vlm_compaction is not None:
            settings["compaction"] = self.vlm_compaction
        elif not self.policy_config:
            settings.setdefault("compaction", {})
        from embodied_studio.models.session.compaction import validate_policy_compaction

        validate_policy_compaction(settings)
        # The evaluation owns the opt-in; model-service defaults cannot restore the stop tool.
        settings["disable_give_up"] = not self.vlm_allow_give_up
        from embodied_studio.tasks.execution_budget import bind_policy_settings

        return bind_policy_settings(self.task_package if bind_task else None, settings)

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides) -> EvaluationConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8")) if path is not None else {}
        if not isinstance(payload, dict):
            raise ValueError("Evaluation configuration must be a JSON object")
        unknown = payload.keys() - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        selected = overrides.get("task_package")
        if selected is not None and overrides.get("assets_root") is None and _bundles_assets(selected):
            # A profile's shared resources serve directories and collection packages; this archive carries its own.
            payload.pop("assets_root", None)
        payload.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**payload)

    # The input paths a record kept in a Studio state folder names relative to that folder.
    STATE_PATHS = ("policy_config", "task_package", "task_cache", "assets_root")

    @classmethod
    def from_record(cls, record: dict, directory: Path) -> EvaluationConfig:
        """The configuration a record kept in ``directory`` holds."""
        return cls(**cls.record_paths(record, directory))

    @classmethod
    def record_paths(cls, record: dict, directory: Path) -> dict:
        """A record's fields with each relative input path joined to ``directory``, the folder that keeps it."""
        return {
            key: str(Path(directory) / value)
            if key in cls.STATE_PATHS and isinstance(value, str) and value and not urlparse(value).scheme
            else value
            for key, value in record.items()
        }

    def record(self, directory: Path) -> dict:
        """This configuration as a record kept in ``directory``: input paths inside that folder are relative to it."""
        values = asdict(self)
        for key in self.STATE_PATHS:
            if values[key] is not None and Path(values[key]).is_relative_to(directory):
                values[key] = Path(values[key]).relative_to(directory).as_posix()
        return values

    def validate_sources(self):
        if self.vlm_route == DESKTOP_ROUTE and self.env_config != "arx_x5":
            raise ValueError(DESKTOP_ROUTE + " requires the ARX environment")
        if not self.policy_config and not self.vlm_model:
            raise ValueError("Select an MLLM model or provide a policy_config")
        self.resolved_policy_settings()
        if self.task_package is None:
            raise ValueError("Select a saved task with task_package; no benchmark task is selected implicitly")
        from embodied_studio.tasks.core import inspect_task

        manifest = inspect_task(self.task_package)
        if manifest.get("evaluation_allowed") is False:
            raise ValueError("Candidate is not admitted for evaluation; qualify and save a new task version")
        from embodied_studio.tasks.packages.package_input import validate_shared_assets

        validate_shared_assets(manifest, self.assets_root)
        if self.tasks and self.tasks != (manifest["task_name"],):
            raise ValueError("A fixed package must be evaluated with its declared task name")
        if self.env_config != manifest["environment"] or self.seed != manifest["seed"]:
            raise ValueError("Environment and seed must match the fixed task version")
        if self.episodes > len(manifest["layouts"]):
            raise ValueError("Requested more episodes than the saved layouts")
        from embodied_studio.policies.selection import saved_groups, validate_robot_selection

        validate_robot_selection(self, saved_groups(self.task_package, manifest))
        return manifest


def source_environment(root: Path, gpu: str) -> dict[str, str]:
    """Import the selected installation's package in the simulator interpreter."""
    from embodied_studio.resources.paths import simulator_import_root

    return {"PYTHONPATH": str(simulator_import_root(root)), "CUDA_VISIBLE_DEVICES": gpu}


def evaluation_plan(config: EvaluationConfig, run_id: str | None = None) -> list[dict]:
    from embodied_studio.resources.paths import source_root
    from embodied_studio.resources.runtime.isolation import kit_arguments

    root = ROOT.resolve()
    manifest = config.validate_sources()
    from embodied_studio.tasks.execution_budget import budget_for_config

    budget = budget_for_config(config)
    run_id = run_id or (datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("run_id must contain only letters, digits, underscores and hyphens")
    task = manifest["task_name"]
    command = [
        config.sim_python,
        "-u",
        str(source_root(root) / "embodied_studio/evaluation/runner/main.py"),
        "--task_name",
        task,
        "--env_cfg_type",
        config.env_config,
        "--seed",
        str(config.seed),
        "--enable_cameras",
        "--kit_args",
        " ".join(
            [
                "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
                *kit_arguments(),
            ]
        ).strip(),
    ]
    if config.headless:
        command.append("--headless")
    env = source_environment(root, config.sim_gpu)
    results_root = Path(config.results_root).resolve() if config.results_root else default_results_root()
    result = (
        Path(run_directory(task, config.env_config, config.seed, run_id, results_root=results_root)) / "_result.json"
    )
    from embodied_studio.simulation.simulation_profiles import READBACK_FILE, REPORT_ENV, package_profile

    env.update(
        EVAL_NUM=str(config.episodes),
        EMBODIED_STUDIO_RUN_ID=run_id,
        EMBODIED_STUDIO_RESULTS_ROOT=str(results_root),
        EMBODIED_STUDIO_VLM_ROUTE=config.vlm_route,
        **{REPORT_ENV: ""},
        EMBODIED_STUDIO_POLICY_CONFIG=str(Path(config.policy_config).resolve()) if config.policy_config else "",
        EMBODIED_STUDIO_POLICY_TRACE=str(result.parent / "policy"),
        EMBODIED_STUDIO_TASK_PACKAGE=str(Path(config.task_package).resolve()),
        EMBODIED_STUDIO_ASSETS_ROOT=str(result.parent / "assets"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    simulation_profile = package_profile(config.task_package)
    if simulation_profile is not None:
        env[REPORT_ENV] = str(result.parent / READBACK_FILE)
    plan = {
        "task": task,
        "run_id": run_id,
        "command": command,
        "cwd": str(root),
        "environment": env,
        "result_file": str(result),
        "execution_budget": budget,
        "simulation_profile": simulation_profile,
        "policy_settings": config.resolved_policy_settings(),
        "runtime_source": {"root": str(root), "selection": "installed_platform"},
    }
    return [plan]


def policy_server_plan(config: EvaluationConfig) -> dict:
    """Command for the evaluated-model service; it needs no task package or simulator assets."""
    # The service serves the model-host half of the same configuration. Without a connection it starts
    # unbound, and each request names the connection it uses.
    settings = replace(config, vlm_endpoint=None).resolved_policy_settings(bind_task=False, require_connection=False)
    if "endpoint" in settings:
        raise ValueError("Use the model-host configuration on the server, without a remote endpoint")
    # The model service only calls model APIs and native clients; it is assigned no GPU.
    environment = source_environment(ROOT, "")
    environment.update(EMBODIED_STUDIO_TASK_PACKAGE="", EMBODIED_STUDIO_ASSETS_ROOT="")
    return {
        "command": [
            config.policy_python,
            "-u",
            "-m",
            "embodied_studio.models.service.server",
            *(["--config", str(Path(config.policy_config).resolve())] if config.policy_config else []),
            "--model",
            settings["model"],
            "--effort",
            settings["effort"],
            *[
                item
                for key in ("connection", "provider")
                if settings.get(key) is not None
                for item in ("--" + key, settings[key])
            ],
            *(["--compaction", json.dumps(settings["compaction"])] if "compaction" in settings else []),
            "--output",
            str(runtime_root() / "vlm-policy"),
            "--host",
            config.policy_host,
            "--port",
            str(config.policy_port),
        ],
        "cwd": str(ROOT),
        "environment": environment,
    }


def validate_result(path: Path, expected_episodes: int) -> dict:
    """A zero process status alone is not a completed native evaluation."""
    if not path.is_file():
        raise ValueError(f"Simulator produced no result: {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Evaluation result must be an object")
    count = result.get("eval_time")
    if type(count) is not int or count != expected_episodes:
        raise ValueError(f"Incomplete evaluation: expected {expected_episodes} episodes, got {count!r}")
    details = result.get("details")
    if not isinstance(details, dict) or len(details) != count:
        raise ValueError("Episode details do not match the evaluation count")
    for key, maximum in (("score", 100), ("success_rate", 1)):
        value = result.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
            raise ValueError(f"Invalid {key}: {value!r}")
    scores, successes, layout_ids = [], [], []
    for detail in details.values():
        if not isinstance(detail, dict) or type(detail.get("success")) is not bool:
            raise ValueError("Invalid episode success field")
        score, layout = detail.get("score"), detail.get("layout_id")
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid episode score")
        if type(layout) is not int or layout < 0:
            raise ValueError("Invalid layout identity")
        scores.append(score)
        successes.append(detail["success"])
        layout_ids.append(layout)
        validate_episode_records(path.parent, detail, required=True)
    if len(set(layout_ids)) != count:
        raise ValueError("Duplicate episode layouts")
    if not math.isclose(result["score"], sum(scores) / count * 100, abs_tol=1e-6):
        raise ValueError("Aggregate score does not match episode scores")
    if not math.isclose(result["success_rate"], sum(successes) / count, abs_tol=1e-6):
        raise ValueError("Aggregate success rate does not match episode details")
    return result


def _simulator_exit(directory: Path, code: int) -> str:
    """How the simulator exited: the cause it recorded, if any, and the file with the details."""
    failure = directory / "simulator-failure.txt"
    stopped = read_json(directory / "continuation-required.json", {})
    reason = stopped.get("reason") if isinstance(stopped, dict) else None
    if not reason and failure.is_file():
        # A traceback ends with the exception that stopped the simulator.
        try:
            lines = failure.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            lines = []
        reason = lines[-1].strip() if lines else None
    detail = failure if failure.is_file() else directory / "simulator.log"
    return f"Simulator exited {code}" + (f": {reason}" if reason else "") + f"; see {detail}"


def _close_interrupted_sessions(directory: Path) -> None:
    """Close the model service conversations a stopped simulator left open, as Studio's worker does.

    A single-session model service otherwise stays bound to the stopped episode.
    """
    from embodied_studio.models.service.remote import close_remote_sessions

    try:
        close_remote_sessions(directory / "policy")
    except Exception as error:
        (directory / "session-cleanup-error.txt").write_text(type(error).__name__ + "\n")


def run_evaluation(
    config: EvaluationConfig, *, run_id: str | None = None, inherited_fds: tuple[int, ...] = ()
) -> list[dict]:
    """Run the selected saved task against an independently started model service."""
    reports = []
    for plan in evaluation_plan(config, run_id=run_id):
        directory = Path(plan["result_file"]).parent
        directory.mkdir(parents=True, exist_ok=False)
        manifest = {"config": asdict(config), "plan": plan, "status": "running"}
        manifest["execution_budget"] = plan["execution_budget"]
        budget_file = directory / "execution-budget.json"
        budget_file.write_text(json.dumps(plan["execution_budget"], indent=2) + "\n")
        plan["environment"]["EMBODIED_STUDIO_EXECUTION_BUDGET"] = str(budget_file)
        settings = plan["policy_settings"]
        snapshot = directory / "policy.json"
        snapshot.write_text(json.dumps(settings, indent=2) + "\n")
        plan["environment"]["EMBODIED_STUDIO_POLICY_CONFIG"] = str(snapshot)
        from embodied_studio.models.service.remote import public_settings

        manifest["policy_settings"] = public_settings(settings)
        manifest_file = directory / "experiment.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            from embodied_studio.tasks.core import inspect_task, materialize_assets

            package = Path(config.task_package).resolve()
            fixed = inspect_task(package)
            shared = Path(config.assets_root) if config.assets_root else None
            staged_task = directory / "task"
            shutil.copytree(package, staged_task)
            staged = inspect_task(staged_task)
            if (staged["id"], staged["version"]) != (fixed["id"], fixed["version"]):
                raise ValueError("Selected task changed while staging the evaluation")
            materialize_assets(staged_task, shared, directory / "assets", staged)
            manifest["task_identity"] = {"id": fixed["id"], "version": fixed["version"]}
            plan["environment"]["EMBODIED_STUDIO_TASK_PACKAGE"] = str(staged_task)
            manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            with (directory / "simulator.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    plan["command"],
                    cwd=plan["cwd"],
                    env={**os.environ, **plan["environment"]},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=inherited_fds,
                )
            if completed.returncode != 0:
                raise RuntimeError(_simulator_exit(directory, completed.returncode))
            if plan.get("simulation_profile") is not None:
                from embodied_studio.simulation.simulation_profiles import READBACK_FILE, validate_readback

                manifest["simulation_profile_readback"] = validate_readback(
                    json.loads((directory / READBACK_FILE).read_text()),
                    plan["simulation_profile"],
                )
            result = validate_result(Path(plan["result_file"]), config.episodes)
            manifest.update(status="completed", result=result)
            reports.append(manifest)
        except BaseException as exc:
            manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            _close_interrupted_sessions(directory)
            raise
        finally:
            manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            try:
                persist_run(directory)
            except Exception as error:
                # Keep the evaluation outcome; the summary is rebuilt on the next read.
                (directory / "result-summary-error.txt").write_text(type(error).__name__ + "\n")
    return reports
