"""VLM inference service; robot execution and task scoring stay in simulation."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import logging
import math
from pathlib import Path
import threading
import uuid

from embodied_studio.models.connections import PROVIDERS
from embodied_studio.models.service.catalog import discover_models, validate_selection
from embodied_studio.models.service.remote import public_settings
from embodied_studio.models.service.settings import selectable_settings
from embodied_studio.models.session.failure import TransientInferenceError
from embodied_studio.policies.decisions.vlm import VLMClient
from embodied_studio.tasks.optional_budget import within_ceiling

# Connection operations that change a sign-in; they never run during an evaluation.
AUTHENTICATION_OPERATIONS = ("logout", "login", "cancel", "disable", "enable", "import_login")


class VLMModel:
    """One serial conversation; every session operation runs on one owned thread."""

    # The methods the model-service transport may call; every other attribute stays private.
    service_calls = frozenset(
        {
            "connection_action",
            "capabilities",
            "describe_policy",
            "start_session",
            "complete",
            "inference_status",
            "end_session",
        }
    )
    # Calls that need not wait behind an inference in progress: listing models and reading connections use
    # their own threads, describing the service reads only its own settings, and end_session stops that
    # inference before it queues cleanup on the owner thread.
    concurrent_calls = frozenset({"capabilities", "connection_action", "describe_policy", "end_session"})

    def __init__(self, settings, output):
        if "endpoint" in settings:
            raise ValueError(
                "Configure the server with local model settings; endpoint belongs to the simulation client"
            )
        self.settings, self.output = settings, Path(output)
        # Without a default connection the service is unbound: each request names the connection it uses.
        self._unbound = settings.get("connection") is None and settings.get("provider") is None
        self.output.mkdir(parents=True, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-session")
        # Model lists during an episode, while the owner thread may wait minutes for one inference.
        self._catalog_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-catalog")
        self._client = self._identity = None
        # The session end_session is stopping; its pending inference must not start.
        self._stopping_identity = None
        # Sessions their owner ended. A stopping process may still rebind its session id; it must not reopen it.
        self._ended_sessions = set()
        self._connection_lock = threading.Lock()
        self._calls = 0
        self._session_settings = None
        self._models = None
        self._connections = None
        self._request_store = None
        self._cache_only_sessions = set()
        if settings.get("request_recovery"):
            from embodied_studio.models.session.recovery import RequestStore

            self._request_store = RequestStore(self.output / "durable-requests")
            # A restarted service may deliver its cache, but cannot invent a
            # recovered conversation/budget or start another model decision.
            self._cache_only_sessions = {p.name for p in self._request_store.root.iterdir() if p.is_dir()}

    async def connection_action(self, request):
        if not isinstance(request, dict) or set(request) != {"operation", "payload"}:
            raise ValueError("Provide a connection operation and payload")
        if request["operation"] in AUTHENTICATION_OPERATIONS:
            # Refused at once while an inference holds the owner thread; a sign-in change never runs beside
            # a session start, so the owner thread checks again after any start queued before it.
            self._refuse_sign_in_change(request)
            return await self._on_owner(self._connection_action, request)
        return await asyncio.to_thread(self._connection_action, request)

    def _refuse_sign_in_change(self, request):
        if self._identity is not None and request["operation"] in AUTHENTICATION_OPERATIONS:
            raise ValueError("Finish the active evaluation before changing account authentication")

    def _connection_action(self, request):
        from embodied_studio.models.connections import ConnectionManager

        if not isinstance(request["payload"], dict) or "api_key" in request["payload"]:
            raise ValueError("Configure credentials on the inference host; remote connections accept references only")
        self._refuse_sign_in_change(request)
        with self._connection_lock:
            if self._connections is None:
                from embodied_studio.models.agents.registry import ACCOUNT_BACKEND, agent_executable

                # ChatGPT sign-in runs on Codex, whichever family this service's model belongs to.
                self._connections = ConnectionManager(agent_executable(backend=ACCOUNT_BACKEND))
            if request["operation"] != "rename":
                self._models = None
            return self._connections.call(request["operation"], request["payload"])

    async def _on_owner(self, function, *args):
        return await asyncio.get_running_loop().run_in_executor(self._pool, partial(function, *args))

    def _close_account(self):
        try:
            if self._client is not None:
                self._client.close()
        finally:
            if self._request_store is not None and self._identity is not None:
                self._cache_only_sessions.add(self._identity)
            self._client = self._identity = self._session_settings = None
            self._stopping_identity = None
            self._calls = 0

    def _capabilities(self, selection=None):
        from embodied_studio.models.connections import OFFICIAL_PROVIDERS, ConnectionStore, provider_for
        from embodied_studio.models.providers.registry import validate_model_selection
        from embodied_studio.models.providers.selection import (
            is_model_selector,
            model_family,
            selection as resolve_family,
        )
        from embodied_studio.models.service.catalog import (
            AUTO,
            build_connection_catalog,
            connection_capabilities,
            select_model,
            selection_family,
        )
        from embodied_studio.models.service.settings import bind_model_route, rebind_model_settings

        request = selection or {}
        if set(request) - {"connection", "provider", "model", "effort", "model_family", "compaction", "verify"}:
            raise ValueError("Invalid model catalogue selection")
        settings = {
            **self.settings,
            **{key: request[key] for key in ("connection", "provider", "compaction") if key in request},
        }
        verify = request.get("verify", False)
        model = request.get("model")
        effort = request.get("effort")
        if not (type(verify) is bool or verify == AUTO):
            raise ValueError("verify must be true, false or auto")
        if verify is not False and not model:
            raise ValueError("Model verification requires a specific model")
        if verify is not False and self._identity is not None:
            # A verification request would hold this owner thread while an episode waits for inference.
            if verify is True:
                raise ValueError("Finish the active evaluation before verifying a model on this model service")
            verify = False
        store = ConnectionStore()
        if "connection" in request and "provider" not in request:
            settings["provider"] = store.get(request["connection"])["provider"]
        connection = store.resolve(settings)
        family = request.get("model_family")
        workspace = self.output / "catalog"
        if connection["provider"] in OFFICIAL_PROVIDERS:
            result = connection_capabilities(
                connection["id"],
                settings=settings,
                workspace=workspace,
                model=model,
                effort=effort,
                store=store,
                verify=verify,
                family=family,
            )
            return {**result, "connections": store.list()}
        if model is not None:
            # The catalogue row's family, else the one this service's connection determines.
            family = family or selection_family(connection, model, self.settings)
            if family is None and not is_model_selector(model) and model_family(model) is None:
                # A Codex catalogue can list IDs without a family prefix. The native
                # catalogue below still decides whether this exact ID is selectable.
                family = resolve_family({"model": model})["model_family"]
            choice = validate_model_selection(
                model, effort or settings["effort"], provider=provider_for(settings), family=family
            )
            settings = rebind_model_settings(settings, choice)
        elif self._unbound and is_model_selector(settings["model"]):
            # An unbound service lists a connection with its default model bound to that connection's route.
            settings = bind_model_route(settings)
        if selection or provider_for(settings) == "chatgpt":
            models = discover_models(settings, workspace)
        else:
            if self._models is None:
                self._models = discover_models(settings, workspace)
            models = self._models
        catalog = build_connection_catalog(
            {
                "models": models,
                "defaults": {key: settings[key] for key in ("model", "effort")},
                "connections": store.list(),
            },
            settings,
            connection,
            store=store,
        )
        if model is None:
            return catalog
        return select_model(catalog, settings, connection, workspace, verify=verify, store=store)

    async def capabilities(self, selection=None):
        if self._identity is not None:
            # An active episode never verifies here, so listing need not wait behind its inference.
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._catalog_pool, partial(self._capabilities, selection))
        return await self._on_owner(self._capabilities, selection)

    def describe_policy(self):
        from embodied_studio.models.service.service_identity import identity
        from embodied_studio.policies.selection import STRATEGIES

        return identity([s.id for s in STRATEGIES], settings=public_settings(self.settings))

    def _start_session(self, request):
        if not isinstance(request, dict) or set(request) != {"session_id", "settings"}:
            raise ValueError("Invalid MLLM session request")
        from embodied_studio.models.providers.selection import selection as resolve_family
        from embodied_studio.models.service.settings import bind_service_selection
        from embodied_studio.models.session.recovery import checked_identity

        identity, selection = request["session_id"], bind_service_selection(request["settings"], self.settings)
        checked_identity(identity)
        if identity in self._ended_sessions:
            raise ValueError("This inference session was ended; start a new session")
        expected = public_settings(self.settings)
        choice_fields = selectable_settings(selection, self.settings)
        if (
            not isinstance(selection, dict)
            or not {"model", "effort", "disable_give_up", "max_motion_seconds", "max_calls", "purpose"}
            <= selection.keys()
            or set(selection) - choice_fields != set(expected) - choice_fields
            or type(selection.get("disable_give_up")) is not bool
            or any(selection[key] != expected[key] for key in expected if key not in choice_fields)
            # The task sets its own call budget within this service's ceiling; purpose only describes the run.
            or not within_ceiling(selection["max_calls"], self.settings["max_calls"])
            or not isinstance(selection["purpose"], str)
            or not selection["purpose"].strip()
        ):
            raise ValueError(
                "Experiment/model-server settings mismatch; only "
                + ", ".join(sorted(choice_fields))
                + " may change, and max_calls only within the service ceiling"
            )
        # The task owns this simulation limit. Different tasks can share one inference host.
        duration = selection.get("max_motion_seconds")
        if duration is not None and (
            type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
        ):
            raise ValueError("max_motion_seconds must be finite and positive or null")
        if self._identity is not None:
            if identity != self._identity:
                raise ValueError("Another inference session owns this model")
            if selection != public_settings(self._session_settings):
                raise ValueError("Model, reasoning effort and give_up selection are fixed for the active episode")
            return {"settings": selection}
        connection = {k: selection[k] for k in ("connection", "provider") if k in selection}
        requested = {**connection, "model": selection["model"], "effort": selection["effort"]}
        if "model_family" in selection:
            requested["model_family"] = selection["model_family"]
        if "compaction" in selection:
            requested["compaction"] = selection["compaction"]
        available = self._capabilities(requested)["models"]
        validate_selection(available, selection["model"], selection["effort"])
        from embodied_studio.models.client_settings import validate_client
        from embodied_studio.models.providers.selection import validate_family_settings
        from embodied_studio.models.service.settings import rebind_model_settings

        base = {k: v for k, v in self.settings.items() if k not in {"model_family", "compaction"}}
        resolve_family(selection)
        next_settings = rebind_model_settings(base, selection)
        if "client" in choice_fields:
            # This host checks those options and adds its own command for that family's client.
            next_settings = validate_client(next_settings)
            validate_family_settings(next_settings)
        from embodied_studio.models.session.compaction import validate_policy_compaction

        validate_policy_compaction(next_settings)
        self._session_settings = next_settings
        self._identity = identity
        return {"settings": selection}

    async def start_session(self, request):
        return await self._on_owner(self._start_session, request)

    def _complete(self, request, *, retain_on_failure=False):
        required = {"session_id", "settings", "messages", "schema"}
        if (
            not isinstance(request, dict)
            or not required <= set(request)
            or set(request) - required - {"single_attempt"}
            or type(request.get("single_attempt", False)) is not bool
        ):
            raise ValueError("Invalid MLLM observation request")
        if self._identity is None:
            raise ValueError("Start an inference session before sending observations")
        if request["session_id"] != self._identity:
            raise ValueError("Another inference session owns this model")
        if request["settings"] != public_settings(self._session_settings):
            raise ValueError("Active experiment settings mismatch")
        if self._session_settings["max_calls"] is not None and self._calls >= self._session_settings["max_calls"]:
            raise ValueError("MLLM decision budget exhausted")
        try:
            if self._client is None:
                self._client = VLMClient(self._session_settings, self.output / ("session-" + uuid.uuid4().hex))
            if self._stopping_identity == self._identity:
                raise InterruptedError("The owning policy stopped this session before inference")
            self._calls += 1
            if request.get("single_attempt", False):
                return self._client.complete_one_attempt(request["messages"], request["schema"])
            return self._client.complete(request["messages"], request["schema"])
        except TransientInferenceError as error:
            if error.http_status == 429:
                self._calls -= 1
            if request.get("single_attempt", False):
                # The caller owns retry accounting. Preserve the logical
                # session and its consumed budget; never expose provider prose.
                return {"inference_error": error.record()}
            if not retain_on_failure:
                self._close_account()
            raise
        except BaseException as error:
            if not retain_on_failure:
                self._close_account()
            elif not isinstance(error, Exception):
                # Shutdown and original task-wall exceptions are control flow,
                # never a recoverable provider response. The persisted request
                # remains submitted/unknown for a subsequent explicit audit.
                raise
            attempts = getattr(error, "inference_attempts", None)
            if attempts:
                if retain_on_failure and self.settings.get("request_recovery"):
                    from embodied_studio.models.session.recovery import classify_failure

                    return {"inference_failure": classify_failure(error)}
                return {"inference_failure": {"error_type": type(error).__name__, "attempt_usage": attempts}}
            raise

    async def complete(self, request):
        if self.settings.get("request_recovery"):
            return await self._on_owner(self._complete_durable, request)
        return await self._on_owner(self._complete, request)

    def _complete_durable(self, request):
        from embodied_studio.models.session.recovery import SINGLE_ATTEMPT_BYPASS, classify_failure

        if isinstance(request, dict) and request.get("single_attempt", False):
            raise ValueError(SINGLE_ATTEMPT_BYPASS)
        if not isinstance(request, dict) or "inference_request_id" not in request:
            raise ValueError("Durable inference requires an explicit request identity")
        request_id = request["inference_request_id"]
        payload = {k: v for k, v in request.items() if k != "inference_request_id"}
        session = payload.get("session_id")
        if session != self._identity or payload.get("settings") != public_settings(self._session_settings):
            raise ValueError("Durable inference session/settings differ")
        if session in self._cache_only_sessions:
            cached = self._request_store.status(session, request_id)
            if cached.get("phase") == "not_submitted":
                raise ValueError(
                    "This model service restarted; it delivers only answers it completed before the restart"
                )
            return cached
        _, owns_submission = self._request_store.begin(session, request_id)
        if owns_submission:
            try:
                response = self._complete(payload, retain_on_failure=True)
                if isinstance(response, dict) and "inference_failure" in response:
                    self._request_store.pending(session, request_id, response["inference_failure"])
                else:
                    self._request_store.complete(session, request_id, response)
            except Exception as error:
                self._request_store.pending(session, request_id, classify_failure(error))
        return self._request_store.status(session, request_id)

    def _inference_status(self, request):
        if (
            not self.settings.get("request_recovery")
            or not isinstance(request, dict)
            or set(request) != {"session_id", "inference_request_id"}
        ):
            raise ValueError("Invalid durable inference status request")
        if request["session_id"] != self._identity:
            raise ValueError("Only the owning inference session may read its response")
        return self._request_store.status(request["session_id"], request["inference_request_id"])

    async def inference_status(self, request):
        return await self._on_owner(self._inference_status, request)

    def _end_session(self, request):
        if self._identity is None:
            if isinstance(request, dict) and isinstance(request.get("session_id"), str):
                self._ended_sessions.add(request["session_id"])
            return {"closed": True}
        if request != {"session_id": self._identity}:
            raise ValueError("Only the active session may close the account conversation")
        self._ended_sessions.add(self._identity)
        self._close_account()
        return {"closed": True}

    async def end_session(self, request):
        # The owner worker may be blocked in native inference. Signal only the
        # authenticated active owner before queueing thread-affine cleanup.
        if self._identity is not None:
            if request != {"session_id": self._identity}:
                raise ValueError("Only the active session may close the account conversation")
            self._ended_sessions.add(self._identity)
            self._stopping_identity = self._identity
            stop = getattr(self._client, "request_stop", None)
            if stop is not None:
                stop()
        return await self._on_owner(self._end_session, request)

    async def _shutdown(self):
        await self._on_owner(self._close_account)
        if self._connections is not None:
            await asyncio.to_thread(self._connections.close)
        self._pool.shutdown(wait=True)
        self._catalog_pool.shutdown(wait=True)


async def serve(settings, output, host, port):
    from embodied_studio.transport.server import ServiceServer, ServiceServerConfig

    model = VLMModel(settings, output)
    server = ServiceServer(model, ServiceServerConfig(host=host, port=port))
    try:
        await server.serve_forever()
    finally:
        await model._shutdown()


def main():
    from embodied_studio.resources.runtime.deployment import HOST, MODEL_SERVICE_PORT

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=MODEL_SERVICE_PORT)
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--compaction", type=json.loads)
    parser.add_argument("--connection")
    parser.add_argument("--provider", choices=PROVIDERS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.config:
        from embodied_studio.models.service.settings import bind_model_route, rebind_model_settings
        from embodied_studio.policies.decisions.vlm import read_settings, validate_settings

        settings = read_settings(args.config)
        if args.connection is not None:
            settings["connection"] = args.connection
            settings.pop("provider", None)
        if args.provider is not None:
            settings["provider"] = args.provider
        if args.model is not None:
            base = {key: value for key, value in settings.items() if key != "model_family"}
            settings = rebind_model_settings(base, {"model": args.model})
        if args.effort is not None:
            settings["effort"] = args.effort
        settings = validate_settings(bind_model_route(settings, require_connection=False), require_connection=False)
    else:
        if not args.model:
            parser.error("provide --model family/model or --config")
        from embodied_studio.models.service.settings import build_settings

        settings = build_settings(args.model, effort=args.effort, connection=args.connection, provider=args.provider)
    if args.compaction is not None:
        settings["compaction"] = args.compaction
    from embodied_studio.models.connections import provider_for
    from embodied_studio.models.session.compaction import validate_policy_compaction

    # Without a default connection the service starts unbound and each request names its connection;
    # with one, the model host serves exactly that connection's route.
    if settings.get("connection") is not None or settings.get("provider") is not None:
        provider_for(settings)
    validate_policy_compaction(settings)
    asyncio.run(serve(settings, args.output, args.host, args.port))


if __name__ == "__main__":
    main()
