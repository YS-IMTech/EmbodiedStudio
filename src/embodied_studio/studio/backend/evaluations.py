"""Evaluation requests: task resolution, policy matching, model catalogues, Runtime uploads and queuing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import tempfile
import zipfile

from embodied_studio.evaluation.evaluation import EvaluationConfig, service_endpoint
from embodied_studio.resources.distribution import MAX_DOWNLOAD_BYTES
from embodied_studio.studio.backend.state import ACTIVE_STATES, project_operation
from embodied_studio.tasks.core import inspect_task

_TASK_SELECTIONS = {"task_package", "project_task", "task_version"}
# Request fields copied onto the profile's configuration as given.
_CONFIG_FIELDS = (
    "vlm_model",
    "vlm_model_family",
    "vlm_effort",
    "vlm_compaction",
    "vlm_planning_mode",
    "vlm_connection",
    "vlm_provider",
    "vlm_allow_give_up",
    "vlm_route",
    "results_root",
)
_REQUEST_FIELDS = {
    "profile",
    *_TASK_SELECTIONS,
    "assets_root",
    "episodes",
    *_CONFIG_FIELDS,
    "service_endpoint",
    "strategy",
    "expected_task",
    "expected_execution_budget",
    "verify_service",
}


class EvaluationService:
    """Validate evaluation requests and queue them; the worker runs them."""

    def __init__(self, studio):
        self.studio = studio

    def resolve_task_reference(self, project, selection):
        studio = self.studio
        keys = set(selection) & _TASK_SELECTIONS
        if len(keys) != 1:
            raise ValueError("Select one saved task version before choosing a policy")
        input_settings = {}
        if "task_package" in selection:
            package = selection["task_package"]
            # A relative path names a place in the state folder, as job records write it.
            if not isinstance(package, str) or not package or not (studio.directory / package).exists():
                raise ValueError("Select a saved-task path on the Studio server")
            assets = _assets_root(selection.get("assets_root"))
            package = studio.directory / package
            if package.is_file() or (package / "task/task.json").is_file():
                from embodied_studio.tasks.packages.package_input import resolve_task_input

                cache = studio.directory / "task-cache"
                resolved = resolve_task_input(package, assets_root=assets, cache=cache)
                package = Path(resolved["package"])
                input_settings.update(assets_root=resolved["assets_root"])
                if package.is_relative_to(cache):
                    input_settings["task_cache"] = str(cache)
            else:
                package = package.resolve()
        elif "project_task" in selection:
            identity = selection["project_task"]
            if not isinstance(identity, dict) or set(identity) != {"id", "version"}:
                raise ValueError("Select a project task id and version")
            studio.project_directory(project)
            package = studio.project_task(project, identity)
        else:
            entry = studio.catalog_entries().get(selection["task_version"])
            if entry is None:
                raise ValueError("Unknown catalog task version")
            package = Path(entry["path"])
        manifest = inspect_task(package)
        if "task_version" in selection and f"{manifest['id']}@{manifest['version']}" != selection["task_version"]:
            raise ValueError("Catalog task identity changed")
        return package, manifest, input_settings

    def policy_options(self, project, selection):
        studio = self.studio
        studio.project_directory(project)
        if not isinstance(selection, dict) or set(selection) - _TASK_SELECTIONS:
            raise ValueError("Select a saved task for policy matching")
        if not selection:
            return studio.policy_services.candidates(None)
        package, _, input_settings = self.resolve_task_reference(project, selection)
        from embodied_studio.policies.selection import inspect_requirements

        requirements = inspect_requirements(package)
        result = studio.policy_services.candidates(requirements)
        from embodied_studio.tasks.execution_budget import budget_for_config, effective_budget, task_definition

        result["execution_budget"] = task_definition(package)
        for strategy in result["strategies"]:
            if not strategy["compatible"]:
                continue
            strategy["execution_budget"] = effective_budget(package, strategy["route"])
            for service in strategy["services"]:
                config = replace(
                    studio.environment.evaluation_config(service["id"]),
                    task_package=str(package),
                    env_config=requirements["environment"],
                    **input_settings,
                )
                service["execution_budget"] = budget_for_config(config)
        return result

    def models(
        self,
        profile,
        endpoint=None,
        connection=None,
        provider=None,
        model=None,
        effort=None,
        image_threshold=None,
        *,
        model_family=None,
    ):
        """A connection's catalogue with each model's status; with ``model``, qualify it with its client."""
        from embodied_studio.models.service.catalog import connection_capabilities
        from embodied_studio.models.service.settings import evaluation_selection

        if profile not in self.studio.profiles:
            raise ValueError("Unknown policy profile")
        if model is None and any(value is not None for value in (effort, image_threshold, model_family)):
            raise ValueError("Choose a model before specifying Thinking, family or compaction")
        config = self.studio.environment.evaluation_config(profile)
        if endpoint is not None:
            config = replace(config, vlm_endpoint=endpoint)
        settings = config.resolved_policy_settings(bind_task=False)
        if model is not None:
            compaction = {}
            if image_threshold is not None:
                compaction["image_threshold"] = None if image_threshold == "null" else int(image_threshold)
            choice = evaluation_selection(effort=effort, compaction=compaction)
            settings["compaction"] = choice["vlm_compaction"]
            effort = choice["vlm_effort"]
        return connection_capabilities(
            connection or settings.get("connection"),
            provider=provider or (settings.get("provider") if not connection else None),
            settings=settings,
            workspace=self.studio.directory / "model-catalog",
            model=model,
            effort=effort,
            verify=model is not None,
            family=model_family,
        )

    def upload_runtime(self, project, stream, length):
        from embodied_studio.tasks.packages.package_input import resolve_task_input

        self.studio.project_directory(project)
        if not 0 < length <= MAX_DOWNLOAD_BYTES:
            raise ValueError(f"Runtime ZIP must be nonempty and at most {MAX_DOWNLOAD_BYTES // 1024**3} GiB")
        cache = self.studio.directory / "task-cache"
        cache.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".zip") as upload:
            remaining = length
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("Incomplete Runtime ZIP upload")
                upload.write(chunk)
                remaining -= len(chunk)
            upload.flush()
            try:
                with zipfile.ZipFile(upload.name) as archive:
                    if "bundle.json" in archive.namelist():
                        raise ValueError("Choose a Runtime ZIP. Use Import Full for editable projects.")
                resolved = resolve_task_input(upload.name, cache=cache)
            except zipfile.BadZipFile as error:
                raise ValueError("Invalid Runtime ZIP") from error
        # The payload root of the cached view, which a task_package selection accepts again.
        return {
            "id": resolved["id"],
            "version": resolved["version"],
            "task_package": str(Path(resolved["package"]).parent),
        }

    @project_operation
    def queue(self, project, body):
        request = self.prepare(project, body)
        return self.studio.store.submit(project, "evaluation", request)

    def prepare(self, project, body):
        """Resolve and validate a request without starting or queuing work."""
        self.studio.project_directory(project)
        self.studio.policy_services.refresh()
        self._checked_body(body)
        config = self._profile_config(project, body)
        manifest = config.validate_sources()
        if "expected_task" in body and body["expected_task"] != {"id": manifest["id"], "version": manifest["version"]}:
            raise ValueError("The selected task version changed. Refresh policy choices before running.")
        robots = self._strategy_robots(config, body)
        config = self._verified_selection(config, body)
        return self._request(config, body, manifest, robots)

    def _checked_body(self, body):
        if not isinstance(body, dict) or set(body) - _REQUEST_FIELDS:
            raise ValueError("Select a profile and a saved task package, project task or catalog version")
        if body.get("profile") not in self.studio.profiles:
            raise ValueError("Unknown policy profile")

    def _profile_config(self, project, body):
        """The profile's configuration with the request's task, model and output choices applied."""
        studio = self.studio
        config = studio.environment.evaluation_config(body["profile"])
        if "service_endpoint" in body:
            address = body["service_endpoint"]
            service_endpoint(address)
            config = replace(config, vlm_endpoint=address)
        if len(set(body) & _TASK_SELECTIONS) > 1:
            raise ValueError("Choose a saved task package, project task or one catalog version")
        if "assets_root" in body and "task_package" not in body:
            raise ValueError("An asset root override requires an independently loaded task package")
        if set(body) & _TASK_SELECTIONS:
            package, manifest, input_settings = self.resolve_task_reference(project, body)
            assets = input_settings.get("assets_root", body.get("assets_root", config.assets_root))
            imported_assets = studio.project_directory(project) / "resources"
            if "project_task" in body and imported_assets.is_dir():
                assets = str(imported_assets)
            config = replace(
                config,
                tasks=(manifest["task_name"],),
                task_package=str(Path(package).resolve()),
                seed=manifest["seed"],
                env_config=manifest["environment"],
                **{**input_settings, "assets_root": _assets_root(assets)},
            )
        if "episodes" in body:
            config = replace(config, episodes=body["episodes"])
        if "vlm_model" in body and "vlm_model_family" not in body:
            # Another model than the profile's: its connection determines the family.
            config = replace(config, vlm_model_family=None)
        config = replace(config, **{key: body[key] for key in _CONFIG_FIELDS if key in body})
        from embodied_studio.models.service.settings import evaluation_selection

        config = replace(
            config,
            **evaluation_selection(
                model=config.vlm_model,
                effort=body.get("vlm_effort"),
                compaction=body.get("vlm_compaction"),
            ),
        )
        if config.results_root is None:
            config = replace(config, results_root=str(studio.default_results_root))
        return config

    @staticmethod
    def _strategy_robots(config, body):
        """The robots of the selected strategy, which must still match the saved task."""
        if "strategy" not in body:
            return []
        from embodied_studio.policies.selection import inspect_requirements, match_strategy, strategy_for_config

        strategy = strategy_for_config(config)
        if strategy is None or strategy.id != body["strategy"]:
            raise ValueError("The selected policy service or route changed. Select a compatible strategy again.")
        requirements = inspect_requirements(config.task_package)
        if not match_strategy(strategy, requirements)["compatible"]:
            raise ValueError("The selected strategy is incompatible with this saved task")
        return requirements["robots"]

    def _verified_selection(self, config, body):
        """The configuration bound to the model and Thinking level its connection verified."""
        if type(body.get("verify_service", False)) is not bool:
            raise ValueError("verify_service must be a boolean")
        if body.get("verify_service"):
            from embodied_studio.models.service.service_identity import inspect_service

            checked = inspect_service(config)
            if checked["status"] != "connected":
                raise ValueError(checked["detail"])
        from embodied_studio.models.providers.selection import selection
        from embodied_studio.models.service.catalog import catalog_entry, connection_capabilities, validate_selection

        settings = config.resolved_policy_settings()
        if "endpoint" not in settings:
            raise ValueError("Studio MLLM profiles require the independent model service")
        # The first run of a model and Thinking level on a connection, or of a new client release, qualifies them.
        available = connection_capabilities(
            settings.get("connection"),
            provider=settings.get("provider"),
            settings=settings,
            workspace=self.studio.directory / "model-catalog",
            model=settings["model"],
            effort=settings["effort"],
        )
        validate_selection(
            available["models"], settings["model"], settings["effort"], compaction=settings.get("compaction")
        )
        row = catalog_entry(available["models"], settings["model"])
        if row["model_family"] != selection(settings)["model_family"]:
            raise ValueError(
                "The selected model runs with another client on this connection. "
                "Refresh the model list and select it again."
            )
        return replace(
            config,
            vlm_model=settings["model"],
            vlm_effort=settings["effort"],
            vlm_model_family=selection(settings)["model_family"],
            vlm_connection=settings.get("connection"),
            vlm_provider=settings.get("provider"),
        )

    def _request(self, config, body, manifest, robots):
        if not robots:
            from embodied_studio.simulation.robot_groups import saved_robot_groups

            robots = [
                {"id": group.identity, "preset": group.preset}
                for group in saved_robot_groups(config.task_package, manifest) or []
            ]
        from embodied_studio.tasks.execution_budget import budget_for_config

        request = {
            "config": config.record(self.studio.directory),
            "robots": robots,
            "execution_budget": budget_for_config(config),
            "task_identity": {key: manifest[key] for key in ("id", "version")},
        }
        if "expected_execution_budget" in body and body["expected_execution_budget"] != request["execution_budget"]:
            raise ValueError("The effective budget changed. Refresh the selected task and policy before running.")
        return request

    @project_operation
    def queue_benchmarks(self, project, body):
        """Validate the entire selection before atomically queuing any job."""
        from embodied_studio.tasks.catalog.benchmarks import select_benchmarks

        if not isinstance(body, dict):
            raise ValueError("Provide benchmark tasks and evaluation settings")
        settings = dict(body)
        tasks = settings.pop("tasks", "all")
        root = settings.pop("tasks_root", None)
        batch_id = settings.pop("batch_id", None)
        if not isinstance(batch_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{8,80}", batch_id):
            raise ValueError("Provide a unique batch_id to prevent duplicate submissions")
        if set(settings) & _TASK_SELECTIONS:
            raise ValueError("Choose benchmark IDs or an individual task package")
        settings.setdefault("vlm_route", "auto")
        entries = select_benchmarks(tasks, root=root, profile="runtime")
        if not entries:
            raise ValueError("No benchmark tasks were selected")
        requests = []
        for entry in entries:
            request = self.prepare(project, {**settings, "task_package": entry["archive"]})
            request["benchmark"] = {"id": entry["id"], "batch_id": batch_id}
            requests.append(request)
        jobs = self.studio.store.submit_batch(project, "evaluation", requests, batch_id=batch_id)
        return {"batch_id": batch_id, "jobs": jobs}

    @project_operation
    def rerun(self, job_id):
        studio = self.studio
        job = studio.store.get_job(job_id)
        if job["kind"] != "evaluation":
            raise ValueError("Continue an authoring conversation with a new scene request")
        if job["state"] in ACTIVE_STATES:
            raise ValueError("Wait for the current run to finish")
        record = job["request"]["config"]
        # The run's own policy file holds the model settings it resolved, unlike editable host profiles.
        policy = studio.directory / "jobs" / job_id / "policy.json"
        if policy.is_file():
            record = {**record, "policy_config": str(policy)}
        config = EvaluationConfig.from_record(record, studio.directory)
        manifest = config.validate_sources()
        identity = {key: manifest[key] for key in ("id", "version")}
        if job["request"]["task_identity"] != identity:
            raise ValueError("The saved task no longer matches the original run. Select the task again.")
        from embodied_studio.tasks.execution_budget import budget_for_config

        return studio.store.submit(
            job["project_id"],
            "evaluation",
            {
                "config": config.record(studio.directory),
                "task_identity": identity,
                "execution_budget": budget_for_config(config),
                "robots": job["request"]["robots"],
            },
        )


def _assets_root(value):
    """A shared-assets choice, which must be an absolute path on the Studio server."""
    if value is not None and (not isinstance(value, str) or not Path(value).is_absolute()):
        raise ValueError("Select an absolute shared-assets path on the Studio server")
    return value
