"""Read-only model service identification; never resets a session or infers."""

from datetime import UTC, datetime
import uuid

from embodied_studio.policies.selection import strategy_for_config
from embodied_studio.tasks.optional_budget import within_ceiling


def identity(strategy_ids, **extra):
    from embodied_studio.models.service.catalog import PROTOCOL_VERSION

    return {
        "schema_version": 1,
        "strategies": list(strategy_ids),
        "protocol_version": PROTOCOL_VERSION,
        **extra,
    }


def check_identity(reported, strategy_id):
    """Refuse a service that does not run this execution route or speaks another model-service protocol."""
    from embodied_studio.models.service.catalog import PROTOCOL_VERSION, SERVICE_UPDATE

    if strategy_id not in reported["strategies"]:
        raise ValueError("This service does not support the selected execution route")
    if reported.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(SERVICE_UPDATE)


def query_identity(address):
    from embodied_studio.transport.client import ServiceClient

    nonce = uuid.uuid4().hex
    client = ServiceClient(
        url=address, client_id=nonce, connect_timeout_s=3, request_timeout_s=5, max_connect_attempts=1
    )
    try:
        reported = client.call("describe_policy")
        if not isinstance(reported, dict) or reported.get("schema_version") != 1:
            raise ValueError("The service returned an invalid identity")
        strategies = reported.get("strategies")
        if not isinstance(strategies, list) or not strategies or any(not isinstance(item, str) for item in strategies):
            raise ValueError("The service returned an invalid execution-route declaration")
        return reported
    finally:
        client.close()


def inspect_service(config):
    from embodied_studio.models.service.remote import public_settings
    from embodied_studio.models.service.settings import selectable_settings
    from embodied_studio.models.service_config import endpoint_for

    strategy = strategy_for_config(config)
    if strategy is None:
        raise ValueError("This profile does not match a supported execution route")
    address = endpoint_for(config)
    result = {
        "profile_strategy": strategy.id,
        "endpoint": address,
        "checked_at": datetime.now(UTC).isoformat(),
        "inference_tested": False,
    }
    try:
        reported = query_identity(address)
        check_identity(reported, strategy.id)
        local = public_settings(config.resolved_policy_settings())
        remote = reported.get("settings", {})
        if not within_ceiling(local["max_calls"], remote.get("max_calls", 0)):
            raise ValueError("The MLLM service call ceiling is below the configured client budget")
        choices = selectable_settings(local, remote)
        if {k: v for k, v in local.items() if k not in choices} != {
            k: v for k, v in remote.items() if k not in choices
        }:
            raise ValueError("MLLM client settings differ from this service. Add its current service configuration.")
        return {
            **result,
            "status": "connected",
            "identity_verified": True,
            "detail": "Service verified; task inference has not been run.",
        }
    except Exception as error:
        return {**result, "status": "failed", "identity_verified": False, "detail": str(error)[:500]}
