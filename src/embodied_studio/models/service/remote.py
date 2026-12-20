"""Simulation-side VLM inference over the shared model-service protocol."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import threading
import uuid

from embodied_studio.json_files import write_json
from embodied_studio.models.session.failure import TransientInferenceError

# Closing an interrupted conversation waits for its model request in flight: the model service records
# that request's outcome and usage, which can take minutes, before it serves the next session.
CLOSE_TIMEOUT_SECONDS = 1800


def transport_timeout(timeout):
    # A transport timeout only initiates querying the same durable request.
    # It is not a model deadline and must stay bounded for task-wall checks.
    return 30 if timeout is None else timeout + 60


def public_settings(settings):
    from embodied_studio.models.client_settings import public_client

    result = {
        key: value
        for key, value in settings.items()
        if key not in ("client", "endpoint", "planning_mode", "use_task_planning_world")
    }
    if public_client(settings) is not None:
        result["client"] = public_client(settings)
    result.setdefault("disable_give_up", True)
    return result


class RemoteModelClient:
    def __init__(self, settings, workspace):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=False)
        self.settings = public_settings(settings)
        self.identity = uuid.uuid4().hex
        self.calls = 0
        self.requests = 0
        self._stop_requested = threading.Event()
        self.last_response = None
        # The canonical text of every message the service has acknowledged, for the history check.
        self._sent = []
        self.record = {
            "session_id": self.identity,
            "closed": False,
            "endpoint": settings["endpoint"],
            "timeout_seconds": settings["timeout_seconds"],
        }
        self._record_session()
        self._client_arguments = dict(
            url=settings["endpoint"],
            client_id=self.identity,
            # Transport needs time for the model's own deadline and startup.
            request_timeout_s=transport_timeout(settings["timeout_seconds"]),
        )
        self.client = self._connect()
        self._cache_transport_rebind = False
        try:
            reply = self.client.call("start_session", obs={"session_id": self.identity, "settings": self.settings})
            if reply != {"settings": self.settings}:
                from embodied_studio.models.service.settings import accepts_service_binding

                bound = reply.get("settings") if isinstance(reply, dict) and set(reply) == {"settings"} else None
                if not accepts_service_binding(self.settings, bound):
                    raise ValueError("MLLM model-server settings do not match the experiment")
                # The model host owns the route; later requests carry its bound selection.
                self.settings = bound
        except BaseException:
            self.client.close()
            raise

    def complete(self, messages, schema, *, single_attempt=False):
        self._check_stopped()
        if self.settings.get("request_recovery") and single_attempt:
            from embodied_studio.models.session.recovery import SINGLE_ATTEMPT_BYPASS

            error = ValueError(SINGLE_ATTEMPT_BYPASS)
            error.model_request_state = "not_submitted"
            raise error
        import time

        options = {"single_attempt": True} if single_attempt else {}
        from embodied_studio.models.session.context import EMPTY, NATIVE, delta, message_texts

        context_audit = None
        try:
            cursor = (self.last_response or {}).get("inference", {}).get("input_history", {}).get("cursor") or EMPTY
            messages = delta(messages, cursor, self._sent)
            context_audit = {
                "mode": NATIVE,
                "before": messages["before"],
                "after": messages["after"],
                "new_messages": len(messages["messages"]),
            }
        except BaseException as error:
            error.model_request_state = "not_submitted"
            raise
        directory = self.workspace / f"request-{self.requests:04d}"
        directory.mkdir()
        self.requests += 1
        started = time.monotonic()
        request_record = {
            "status": "started",
            "single_attempt": single_attempt,
            "model_request_state": "submission_started",
        }
        write_json(directory / "request.json", request_record, ensure_ascii=False)
        if context_audit is not None:
            write_json(directory / "context-input.json", context_audit, ensure_ascii=False)
        try:
            observation = {
                "session_id": self.identity,
                "settings": self.settings,
                "messages": messages,
                "schema": schema,
                **options,
            }
            if self.settings.get("request_recovery") and not single_attempt:
                from embodied_studio.models.session.recovery import durable_json, recover_response

                observation["inference_request_id"] = uuid.uuid4().hex
                event_index = 0

                def checkpoint(state):
                    nonlocal event_index
                    # The delivery state of this request: each change as an event, the latest as the state.
                    durable_json(
                        directory / "inference-events" / f"{event_index:06d}.json",
                        {"recorded_monotonic": time.monotonic(), **state},
                    )
                    event_index += 1
                    durable_json(directory / "inference-state.json", state)

                def query(reference):
                    # Rebind the same owner after a service-process exit. This is idempotent in the
                    # live service and performs no model decision; a restarted service delivers only
                    # answers it completed before the restart.
                    from embodied_studio.transport.errors import ServerRestartedError

                    def rebind():
                        if self._cache_transport_rebind:
                            self.client.close()
                            self.client = self._connect()
                            self._cache_transport_rebind = False
                        return self.client.call(
                            "start_session", obs={"session_id": self.identity, "settings": self.settings}
                        )

                    try:
                        rebound = rebind()
                    except ServerRestartedError:
                        self._cache_transport_rebind = True
                        rebound = rebind()
                    if rebound != {"settings": self.settings}:
                        raise ValueError("Recovered service settings differ")
                    return self.client.call("inference_status", obs=reference)

                def send(value):
                    from embodied_studio.transport.errors import ServerRestartedError

                    try:
                        return self.client.call("complete", obs=value)
                    except ServerRestartedError:
                        self._cache_transport_rebind = True
                        raise

                response = recover_response(
                    observation,
                    send,
                    query,
                    checkpoint=checkpoint,
                    check_wall=self._check_stopped,
                )
            else:
                response = self.client.call("complete", obs=observation)
            if single_attempt and isinstance(response, dict) and set(response) == {"inference_error"}:
                error = TransientInferenceError.from_record(response["inference_error"])
                write_json(directory / "failure.json", error.record(), ensure_ascii=False)
                directory = directory.rename(self.workspace / f"call-{self.calls:04d}")
                self.calls += 1
                raise error
            if isinstance(response, dict) and set(response) == {"inference_failure"}:
                write_json(directory / "failure.json", response["inference_failure"], ensure_ascii=False)
                raise RuntimeError("Model inference failed; recorded request usage is retained")
            if not isinstance(response, dict) or not isinstance(response.get("inference"), dict):
                raise ValueError("MLLM server returned no structured decision record")
            record = response["inference"]
            if record.get("input_history", {}).get("cursor") != messages["after"]:
                raise ValueError("Native response does not acknowledge the submitted delta")
            if (
                record.get("model") != self.settings["model"]
                or record.get("effort") != self.settings["effort"]
                or (self.settings.get("provider") is not None and record.get("auth") != self.settings["provider"])
                or (
                    self.settings.get("connection") is not None
                    and record.get("connection") != self.settings["connection"]
                )
            ):
                raise ValueError("MLLM server used an unexpected model, reasoning effort or authentication route")
            write_json(directory / "decision.json", record, ensure_ascii=False)
            if "receipt" in record:
                # The model host's receipt of this session, kept with the run trace.
                write_json(self.workspace / "receipt.json", record["receipt"], ensure_ascii=False)
            directory = directory.rename(self.workspace / f"call-{self.calls:04d}")
            self.calls += 1
            request_record["status"] = "completed"
            self.last_response = deepcopy(response)
            self._sent += message_texts(messages["messages"])
            return response
        except BaseException as error:
            error.model_request_state = getattr(error, "model_request_state", "submission_started")
            request_record.update(
                status="failed", error_type=type(error).__name__, model_request_state=error.model_request_state
            )
            if getattr(error, "native_terminal", None):
                from embodied_studio.models.session.recovery import classify_failure

                write_json(directory / "failure.json", classify_failure(error), ensure_ascii=False)
            raise
        finally:
            request_record["latency_seconds"] = time.monotonic() - started
            write_json(directory / "request.json", request_record, ensure_ascii=False)

    def complete_one_attempt(self, messages, schema):
        return self.complete(messages, schema, single_attempt=True)

    def _connect(self, **tuning):
        """A transport to this session's model service; ``tuning`` overrides its timeouts."""
        from embodied_studio.transport.client import ServiceClient

        return ServiceClient(**{**self._client_arguments, **tuning})

    def _check_stopped(self):
        if self._stop_requested.is_set():
            raise RuntimeError("Owning policy stopped this inference request")

    def request_stop(self):
        """Close the same remote owner over a separate, bounded transport."""
        if self._stop_requested.is_set():
            return
        self._stop_requested.set()

        def stop_owner():
            peer = None
            outcome = {
                "session_id": self.identity,
                "status": "pending",
                "model_resubmitted": False,
                "usage_known": False,
            }
            try:
                peer = self._connect(request_timeout_s=2, max_connect_attempts=1)
                reply = peer.call("end_session", obs={"session_id": self.identity})
                if reply != {"closed": True}:
                    raise RuntimeError("Remote owner did not confirm cleanup")
                outcome["status"] = "closed"
            except BaseException as error:
                outcome["error_type"] = type(error).__name__
            finally:
                write_json(self.workspace / "stop-request.json", outcome, ensure_ascii=False)
                if peer is not None:
                    peer.close()

        threading.Thread(target=stop_owner, name="policy-owner-stop", daemon=True).start()

    def close(self):
        try:
            self.client.call("end_session", obs={"session_id": self.identity})
            self.record["closed"] = True
            self._record_session()
        finally:
            self.client.close()

    def _record_session(self):
        write_json(self.workspace / "session.json", self.record)


def close_remote_sessions(trace):
    """Close only conversations recorded by an interrupted simulation process."""
    from embodied_studio.transport.client import ServiceClient

    closed = []
    for path in Path(trace).rglob("session.json"):
        record = json.loads(path.read_text())
        if record["closed"]:
            continue
        client = ServiceClient(
            url=record["endpoint"],
            client_id=record["session_id"],
            request_timeout_s=max(CLOSE_TIMEOUT_SECONDS, transport_timeout(record["timeout_seconds"])),
            max_connect_attempts=1,
        )
        try:
            reply = client.call("end_session", obs={"session_id": record["session_id"]})
            if reply != {"closed": True}:
                raise RuntimeError("Model server did not confirm conversation cleanup")
            record["closed"] = True
            write_json(path, record)
            closed.append(record["session_id"])
        finally:
            client.close()
    return closed
