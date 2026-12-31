"""
Shared retry-with-backoff helper and error classification.

Used by every tool that makes a real external API call (Gemini,
SerpAPI, Hunter.io) and by the main agent's LLM client, so a transient
failure gets retried automatically instead of killing the whole run.

Three kinds of failure are told apart, because they need different
handling:
- Per-minute rate limits (429) — transient, worth retrying with backoff.
- Transient server-side errors (503 "high demand", 502/504) — Google's
  or a provider's side is briefly overloaded; worth retrying too.
- Daily quota exhaustion (a 429 whose quota id says "PerDay") — waiting
  a few seconds cannot help, so it is NOT retried.
Everything else (a bad model name, a bad key) fails immediately —
retrying a permanent failure only delays the same result.

This module is the single definition of these judgments for the whole
project — the evaluation harness imports from here too, so the places
that need them can never quietly disagree.
"""
import re
import time

try:
    import httpx
    _HTTPX_NETWORK_ERRORS = (httpx.TransportError,)  # timeouts, dropped/refused/reset connections, protocol errors
except ImportError:  # pragma: no cover
    _HTTPX_NETWORK_ERRORS = ()
try:
    import requests
    _REQUESTS_NETWORK_ERRORS = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)
except ImportError:  # pragma: no cover
    _REQUESTS_NETWORK_ERRORS = ()

_NETWORK_ERROR_TYPES = _HTTPX_NETWORK_ERRORS + _REQUESTS_NETWORK_ERRORS + (ConnectionError, TimeoutError)
_NETWORK_PHRASES = (
    "server disconnected", "connection reset", "connection aborted",
    "remote end closed", "temporary failure in name resolution", "read timed out",
)

_TRANSIENT_PHRASES = (
    "unavailable", "high demand", "overloaded", "service unavailable",
    "bad gateway", "gateway timeout",
)
_TRANSIENT_STATUS_CODES = re.compile(r"\b(502|503|504)\b")


def is_quota_error(exc: Exception) -> bool:
    """
    Detects a rate-limit/quota exhaustion error by message content,
    since the underlying exception type varies by provider (Gemini,
    SerpAPI, Hunter.io each raise differently).
    """
    message = str(exc).lower()
    return any(sig in message for sig in ["resource_exhausted", "429", "quota", "rate limit"])


def is_daily_quota_error(exc: Exception) -> bool:
    """
    True when the quota error is a per-DAY cap (e.g. Gemini's free
    tier: 20 requests/day). Retrying after a few seconds can't help
    with these — the allowance only resets on the provider's schedule.
    """
    message = str(exc).lower()
    return is_quota_error(exc) and ("perday" in message or "per day" in message)


def is_transient_server_error(exc: Exception) -> bool:
    """
    True for temporary provider-side failures — a 503 "model is
    experiencing high demand", 502/504 gateway errors — that usually
    clear within seconds to minutes and are not the caller's fault.
    """
    message = str(exc).lower()
    return bool(_TRANSIENT_STATUS_CODES.search(message)) or any(p in message for p in _TRANSIENT_PHRASES)


def _exception_chain(exc: BaseException):
    """The exception plus its __cause__/__context__ chain — libraries often wrap the real network error."""
    seen = set()
    while exc is not None and id(exc) not in seen and len(seen) < 6:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def is_transient_network_error(exc: Exception) -> bool:
    """
    True for a dropped/failed/timed-out network connection — e.g.
    httpx.RemoteProtocolError "Server disconnected without sending a
    response", which killed a live run. Classified by exception TYPE
    (anywhere in the cause chain) first, with message phrases as a
    fallback, so a new wording of the same failure class is still
    caught instead of needing another string added each time.
    """
    if any(isinstance(e, _NETWORK_ERROR_TYPES) for e in _exception_chain(exc)):
        return True
    message = str(exc).lower()
    return any(p in message for p in _NETWORK_PHRASES)


def is_transient_error(exc: Exception) -> bool:
    """Any temporary provider-side or network failure (not a quota problem, not the caller's fault)."""
    return is_transient_server_error(exc) or is_transient_network_error(exc)


def is_retryable_error(exc: Exception) -> bool:
    """A failure worth retrying: a transient server error, or a rate limit that isn't a daily cap."""
    if is_daily_quota_error(exc):
        return False
    return is_quota_error(exc) or is_transient_error(exc)


def call_with_backoff(func, *args, max_attempts: int = 3, base_delay: float = 2.0, **kwargs):
    """
    Calls func(*args, **kwargs), retrying with exponential backoff only
    when the failure is retryable (see is_retryable_error). Any other
    exception is raised immediately on the first attempt.

    Delay sequence with the defaults: 2s, 4s (for a 3-attempt call).
    """
    last_exception = None
    for attempt in range(max_attempts):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if not is_retryable_error(e):
                raise
            last_exception = e
            if attempt < max_attempts - 1:
                time.sleep(base_delay * (2 ** attempt))
    raise last_exception
