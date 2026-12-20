"""Model-service endpoint of an evaluation configuration, shared by services and user interfaces."""

from dataclasses import replace

from embodied_studio.evaluation.evaluation import service_endpoint


def endpoint_for(config):
    # The address alone; a profile that names no connection still has one.
    return config.resolved_policy_settings(require_connection=False).get("endpoint", "")


def with_endpoint(config, address):
    service_endpoint(address)
    return replace(config, vlm_endpoint=address)
