"""One model session that decides one action per robot for every robot setup, without advancing simulation.

The caller supplies the user message of each decision and executes the returned actions on the shared
simulation clock. This module has no simulator or private scoring interface.
"""

from concurrent.futures import Future, wait
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import queue
import threading
import time

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

from embodied_studio.models.session.failure import TransientInferenceError
from embodied_studio.policies.decisions.prompt import reply_schema
from embodied_studio.policies.failures import (
    DEFAULT_MAX_RETRIES,
    CapabilityFailure,
    InvalidReply,
    retry_delay_seconds,
)

# A third invalid reply within one decision ends the episode as a model failure.
MAX_INVALID_REPLIES = 3
# The call accounting the budget and every call record use: an HTTP 429 rejection is not a counted call.
CALL_ACCOUNTING = "exclude_http_429"


class DecisionBudgetExhausted(RuntimeError):
    pass


class _PolicyClosed(RuntimeError):
    pass


class _ClientThread:
    """Keep client thread affinity without an unbounded interpreter-exit join.

    A provider may never return. The evaluation must still persist its terminal
    result and exit; the enclosing policy service owns request cancellation and
    final provider usage. A queued close runs on this same thread if it recovers.
    """

    def __init__(self, name):
        self._queue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, function, *args):
        future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("Policy client worker is closed")
            self._queue.put((future, function, args))
        return future

    def _run(self):
        while (item := self._queue.get()) is not None:
            future, function, args = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(function(*args))
            except BaseException as error:
                future.set_exception(error)

    def shutdown(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._queue.put(None)


@dataclass
class TeamBudget:
    max_cycles: int | None = None
    max_calls: int | None = None
    max_simulation_seconds: float | None = None
    cycles: int = 0
    calls: int = 0
    simulation_seconds: float = 0.0
    simulation_actions: int = 0
    request_attempts: int = 0
    rate_limited_requests: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        for name in ("max_cycles", "max_calls"):
            if getattr(self, name) is not None and (type(getattr(self, name)) is not int or getattr(self, name) < 1):
                raise ValueError(f"{name} must be a positive integer")
        if self.max_simulation_seconds is not None and (
            type(self.max_simulation_seconds) not in (int, float)
            or not math.isfinite(self.max_simulation_seconds)
            or self.max_simulation_seconds <= 0
        ):
            raise ValueError("max_simulation_seconds must be finite and positive or null")

    def begin_cycle(self):
        with self._lock:
            if self.max_cycles is not None and self.cycles >= self.max_cycles:
                raise DecisionBudgetExhausted("decision_cycle_budget")
            if self.max_simulation_seconds is not None and self.simulation_seconds >= self.max_simulation_seconds:
                raise DecisionBudgetExhausted("simulation_time_budget")
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise DecisionBudgetExhausted("model_call_budget")
            self.cycles += 1
            return self.cycles

    def claim_call(self):
        with self._lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise DecisionBudgetExhausted("model_call_budget")
            self.calls += 1
            self.request_attempts += 1
            return self.request_attempts

    def release_rate_limited_call(self):
        """Release the reserved quota for HTTP 429; keep its unique attempt ID."""
        with self._lock:
            self.calls -= 1
            self.rate_limited_requests += 1

    def record_owned_rejections(self, count):
        """The durable service already retried confirmed 429s within this call."""
        if type(count) is not int or count < 0:
            raise ValueError("Provide an actual rejected-request count")
        with self._lock:
            self.request_attempts += count
            self.rate_limited_requests += count

    def advance_simulation(self, seconds):
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Simulation elapsed time must be finite and nonnegative")
        with self._lock:
            if (
                self.max_simulation_seconds is not None
                and self.simulation_seconds + seconds > self.max_simulation_seconds + 1e-7
            ):
                raise DecisionBudgetExhausted("simulation_time_budget")
            self.simulation_seconds += seconds
            self.simulation_actions += 1

    def report(self):
        with self._lock:
            return {
                "cycles": self.cycles,
                "model_calls": self.calls,
                "request_attempts": self.request_attempts,
                "rate_limited_requests": self.rate_limited_requests,
                "call_accounting": CALL_ACCOUNTING,
                "simulation_seconds": self.simulation_seconds,
                "simulation_actions": self.simulation_actions,
                "max_cycles": self.max_cycles,
                "max_calls": self.max_calls,
                "max_simulation_seconds": self.max_simulation_seconds,
            }


def parse_reply(text, tools):
    """Validate one reply against the robot tools; return {robot_id: {"tool", "arguments"}}."""
    try:
        reply = json.loads(text)
    except (TypeError, ValueError):
        raise InvalidReply("the reply is not a JSON object") from None
    if not isinstance(reply, dict):
        raise InvalidReply("the reply is not a JSON object")
    unknown = [key for key in reply if key not in tools]
    if unknown:
        raise InvalidReply(f"{unknown[0]!r} is not a robot id; the robot ids are {', '.join(tools)}")
    decisions = {}
    for rid, items in tools.items():
        if rid not in reply:
            raise InvalidReply(f"no decision for {rid}")
        value = reply[rid]
        if not isinstance(value, dict) or set(value) != {"tool", "arguments_json"}:
            raise InvalidReply(f'{rid}: give exactly "tool" and "arguments_json"')
        by_name = {tool["name"]: tool for tool in items}
        if value["tool"] not in by_name:
            raise InvalidReply(f'{rid}: "{value["tool"]}" is not one of {rid}\'s tools ({", ".join(by_name)})')
        if not isinstance(value["arguments_json"], str):
            raise InvalidReply(f"{rid}: arguments_json must be a JSON-encoded string")
        try:
            arguments = json.loads(value["arguments_json"])
        except ValueError as error:
            raise InvalidReply(f"{rid}: arguments_json is not valid JSON ({error})") from None
        error = best_match(Draft202012Validator(by_name[value["tool"]]["parameters"]).iter_errors(arguments))
        if error is not None:
            where = "".join(f"[{part!r}]" if isinstance(part, int) else f".{part}" for part in error.absolute_path)
            raise InvalidReply(f"{rid}: {value['tool']} arguments{where}: {error.message}")
        decisions[rid] = {"tool": value["tool"], "arguments": arguments}
    return decisions


class TeamPolicy:
    def __init__(self, tools, client_factory, system, output, *, budget):
        """tools: {robot_id: [tool, ...]} in decision order; system: the episode's system prompt."""
        self.tools, self.budget = tools, budget
        self.schema = reply_schema(tools)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self._trace_lock = threading.Lock()
        self._closing = threading.Event()
        self._cleanup = None
        self.worker = self.client = None
        self.messages = [{"role": "system", "content": system}]
        try:
            self.worker = _ClientThread(name="vlm-team")
            self.client = self.worker.submit(client_factory).result()
        except BaseException:
            self.close()
            raise

    def close(self, *, timeout=2.0):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Cleanup timeout must be finite and nonnegative")
        if self._closing.is_set():
            return self._cleanup
        self._closing.set()
        errors, future = [], None
        if self.worker is not None:
            try:
                if self.client is not None:
                    stop = getattr(self.client, "request_stop", None)
                    if stop is not None:
                        try:
                            stop()  # This hook only signals; thread-affine close stays queued.
                        except Exception as error:
                            errors.append(f"team stop: {type(error).__name__}")
                    future = self.worker.submit(self.client.close)
            except Exception as error:
                errors.append(f"team: {type(error).__name__}")
            finally:
                self.worker.shutdown()
        pending = []
        if future is not None:
            wait([future], timeout=timeout)
            if not future.done():
                pending.append("team")
            else:
                try:
                    future.result()
                except BaseException as error:
                    errors.append(f"team: {type(error).__name__}")
        self._cleanup = {
            "status": "pending" if pending else ("failed" if errors else "complete"),
            "pending_owners": pending,
            "pending_usage_known": not pending,
            "errors": errors,
            "scope": "Client cleanup only; pending inference usage remains unknown until reported.",
        }
        (self.output / "cleanup.json").write_text(json.dumps(self._cleanup) + "\n")
        return self._cleanup

    def _record(self, record):
        with self._trace_lock:
            with (self.output / "calls.jsonl").open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _call(self, invalid):
        """One counted model call, retried only for transient HTTP failures.

        Returns the response and its call record; decide() records it once the reply is checked.
        """
        transient_retries = 0
        while True:
            if self._closing.is_set():
                raise _PolicyClosed("Policy closed before another request")
            number = self.budget.claim_call()
            started = time.monotonic()
            record = {
                "call": number,
                "cycle": self.budget.cycles,
                "owner": "team",
                "phase": "action",
                "repair": invalid,
                "http_retry": transient_retries,
                "max_invalid_replies": MAX_INVALID_REPLIES,
                "call_accounting": CALL_ACCOUNTING,
                "budget_counted": True,
            }
            try:
                client = self.client
                durable = client.settings.get("request_recovery") is True
                complete = client.complete if durable else client.complete_one_attempt
                response = complete(self.messages, self.schema)
                record["response"] = response
                if self._closing.is_set():
                    record["status"] = "response_discarded_after_stop"
                    raise _PolicyClosed("Late response retained without executing actions")
                if durable:
                    attempts = response.get("inference", {}).get("attempt_usage") or []
                    rejected = sum(
                        a.get("http_status") == 429 and a.get("rejection_retry_eligible") is True for a in attempts[:-1]
                    )
                    self.budget.record_owned_rejections(rejected)
                    record["service_rate_limited_attempts"] = rejected
                self.messages.append({"role": "assistant", "content": response["reply"]})
                record["wall_seconds"] = time.monotonic() - started
                return response, record
            except TransientInferenceError as error:
                record.update(status="transient_inference_failure", failure=error.record())
                if error.http_status == 429:
                    self.budget.release_rate_limited_call()
                    record["budget_counted"] = False
                record["wall_seconds"] = time.monotonic() - started
                if transient_retries >= DEFAULT_MAX_RETRIES:
                    self._record(record)
                    raise
                counters = self.budget.report()
                if counters["max_calls"] is not None and counters["model_calls"] >= counters["max_calls"]:
                    self._record(record)
                    raise DecisionBudgetExhausted("model_call_budget") from None
                delay = retry_delay_seconds(transient_retries)
                record["retry_delay_seconds"] = delay
                self._record(record)
                transient_retries += 1
            except BaseException as error:
                record.setdefault("status", "inference_failed")
                record["error"] = f"{type(error).__name__}: {error}"
                if getattr(error, "model_request_state", None) == "not_submitted":
                    record["model_request_state"] = "not_submitted"
                record["wall_seconds"] = time.monotonic() - started
                self._record(record)
                raise
            # No robot action has started. Retry the identical request; HTTP 429 releases its quota.
            time.sleep(delay)

    def decide(self, content, prepare):
        """content: this decision's user message parts.

        prepare(decisions) checks each robot's action before execution, on the simulation thread, and
        returns what the caller executes; it raises InvalidReply for an action that cannot run as written.
        """
        if self._closing.is_set():
            raise _PolicyClosed("Policy is closed")
        cycle = self.budget.begin_cycle()
        self.messages.append({"role": "user", "content": content})
        invalid = 0
        while True:
            response, record = self.worker.submit(self._call, invalid).result()
            record["status"] = "received"
            try:
                decisions = parse_reply(response["reply"], self.tools)
                prepared = prepare(decisions)
                break
            except InvalidReply as error:
                record.update(status="invalid_output", error=str(error))
                invalid += 1
                if invalid >= MAX_INVALID_REPLIES:
                    raise CapabilityFailure(f"{MAX_INVALID_REPLIES} invalid replies in one decision: {error}") from None
                self.messages.append({"role": "user", "content": [{"type": "text", "text": f"invalid reply: {error}"}]})
            finally:
                self._record(record)
        (self.output / f"cycle-{cycle:04d}.json").write_text(
            json.dumps(
                {"cycle": cycle, "decisions": decisions, "invalid_replies": invalid, "budget": self.budget.report()},
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        return decisions, prepared
