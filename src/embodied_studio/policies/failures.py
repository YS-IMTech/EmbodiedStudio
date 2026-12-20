"""Failure kinds an agent episode distinguishes, and model-call retry pacing."""

from __future__ import annotations

import random

DEFAULT_MAX_RETRIES = 12
# Retries back off up to 30 s: a rate limit is the steady state when many
# episodes share one account, so the ladder must outlast a throttling window.
_RETRY_BACKOFF = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)


class CapabilityFailure(Exception):
    """Model-side failure: too many invalid replies in one decision."""


class InvalidReply(Exception):
    """A reply the host cannot execute as written; the model is told why and replies again."""


class InfrastructureFailure(BaseException):
    """Provider or configuration failure, never scored as a policy outcome.

    Derived from ``BaseException`` so a generic per-layout ``except Exception``
    cannot fold an outage into the success rate; handlers catch it by name.
    """


def retry_delay_seconds(attempt: int) -> float:
    """Delay before the next attempt, jittered so simultaneous rejections spread out."""
    return _RETRY_BACKOFF[min(attempt, len(_RETRY_BACKOFF) - 1)] * (1.0 + random.random())
