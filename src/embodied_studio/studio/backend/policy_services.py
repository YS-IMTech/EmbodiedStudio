"""User-registered model services per execution route, separate from the platform catalogue."""

from dataclasses import asdict, replace
from datetime import UTC, datetime
import fcntl
import json
import threading

from embodied_studio.evaluation.evaluation import EvaluationConfig, service_endpoint
from embodied_studio.json_files import write_json
from embodied_studio.models.service_config import endpoint_for, with_endpoint
from embodied_studio.policies.selection import STRATEGIES, match_strategy, strategy_by_id, strategy_for_config

# The format version of policy-services.json.
SCHEMA_VERSION = 1


class PolicyServices:
    def __init__(self, studio):
        self.studio = studio
        self.path = studio.directory / "policy-services.json"
        self.lock = threading.RLock()

    def read(self):
        if not self.path.exists():
            return {"schema_version": SCHEMA_VERSION, "revision": 0, "services": {}}
        data = json.loads(self.path.read_text())
        if data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("services"), dict):
            raise ValueError("Invalid saved policy services")
        return data

    def refresh(self):
        profiles = dict(self.studio.profiles)
        for identity, entry in self.read()["services"].items():
            profiles[identity] = (entry["title"], EvaluationConfig.from_record(entry["config"], self.studio.directory))
        self.studio.profiles = profiles

    def describe(self):
        self.refresh()
        data = self.read()
        return {
            "revision": data["revision"],
            "strategies": [item.public() for item in STRATEGIES],
            "services": [
                {
                    "id": identity,
                    "title": title,
                    "strategy": strategy_for_config(config).id if strategy_for_config(config) else None,
                    "endpoint": endpoint_for(self.studio.environment.evaluation_config(identity)),
                }
                for identity, (title, config) in self.studio.profiles.items()
            ],
        }

    def candidates(self, task):
        self.refresh()
        result = []
        for strategy in STRATEGIES:
            services = []
            for identity, (title, base) in self.studio.profiles.items():
                if strategy_for_config(base) != strategy:
                    continue
                config = self.studio.environment.evaluation_config(identity)
                services.append(
                    {"id": identity, "title": title, "endpoint": endpoint_for(config), "status": "unchecked"}
                )
            result.append(
                {
                    **strategy.public(),
                    **match_strategy(strategy, task),
                    "services": services,
                    "configured": bool(services),
                }
            )
        return {"task": task, "strategies": result}

    def register(self, payload):
        strategy, configured, client_settings = self._registered_config(payload)
        self.studio.directory.mkdir(parents=True, exist_ok=True)
        with self.lock, (self.path.with_suffix(".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self.read()
            if type(payload["revision"]) is not int or payload["revision"] != current["revision"]:
                raise ValueError("Policy services changed in another window. Reload before saving.")
            identity = strategy.id
            suffix = 2
            while identity in self.studio.profiles or identity in current["services"]:
                identity = f"{strategy.id}-{suffix}"
                suffix += 1
            if client_settings is not None:
                configured = replace(
                    configured, policy_config=str(self._client_settings_file(identity, client_settings))
                )
            self._save(current, identity, strategy.title, configured)
        self.refresh()
        return {**self.describe(), "created_id": identity}

    def _registered_config(self, payload):
        """The route, its evaluation config at the service address, and the service's client settings.

        The settings are None while the service is offline; it is then registered unchecked.
        """
        if not isinstance(payload, dict) or set(payload) != {"revision", "strategy", "endpoint"}:
            raise ValueError("Provide revision, strategy and service endpoint")
        strategy = strategy_by_id(payload["strategy"])
        if strategy is None:
            raise ValueError("Select a registered platform strategy")
        address = payload["endpoint"]
        if not isinstance(address, str):
            raise ValueError("Provide a policy service address")
        service_endpoint(address)
        self.refresh()
        configs = [config for _, config in self.studio.profiles.values()]
        if not configs:
            if self.studio.authoring is None:
                raise ValueError("Configure the simulation runtime before adding a policy service")
            author = self.studio.authoring.config
            configs = [EvaluationConfig(sim_python=author.sim_python, sim_gpu=author.gpu)]
        config = asdict(configs[0])
        config.update(
            tasks=(),
            task_package=None,
            env_config=strategy.environment,
            vlm_route=strategy.route,
            vlm_allow_give_up=False,
        )
        configured = with_endpoint(EvaluationConfig(**config), address)
        client_settings = None
        from embodied_studio.models.service.service_identity import check_identity, query_identity

        try:
            reported = query_identity(address)
        except ConnectionError:
            reported = None  # Offline registration remains visibly unchecked.
        if reported is not None:
            check_identity(reported, strategy.id)
            from embodied_studio.models.client_settings import remote_client
            from embodied_studio.policies.decisions.vlm import validate_settings

            client_settings = remote_client(
                {
                    **configured.resolved_policy_settings(),
                    **reported["settings"],
                    "endpoint": address,
                    "disable_give_up": True,
                }
            )
            # Validate before retaining the service's public inference settings (never credentials).
            validate_settings(client_settings)
        return strategy, configured, client_settings

    def _client_settings_file(self, identity, client_settings):
        """The file holding this service's client settings."""
        path = self.studio.directory / "policy-clients" / f"{identity}.json"
        write_json(path, client_settings)
        return path

    def _save(self, current, identity, title, config):
        """Add one service to the saved list and write it as the next revision."""
        current["services"][identity] = {"title": title, "config": config.record(self.studio.directory)}
        current["revision"] += 1
        current["saved_at"] = datetime.now(UTC).isoformat()
        write_json(self.path, current)

    def check(self, identity, endpoint=None):
        self.refresh()
        if identity not in self.studio.profiles:
            raise ValueError("Configure this policy service first")
        config = self.studio.environment.evaluation_config(identity)
        if endpoint is not None:
            config = with_endpoint(config, endpoint)
        from embodied_studio.models.service.service_identity import inspect_service

        return inspect_service(config)
