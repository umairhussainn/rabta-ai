"""
Lightweight in-process TTL cache.

Wraps a function so identical calls within a time window return the
cached result instead of repeating a real API call. This matters
because the free-tier API quotas this project runs on (Gemini: 20
requests/day, SerpAPI: 250/month, Hunter.io: 25/month) are easy to
burn through — if the agent (or a batch evaluation run) happens to
look up the same company or run the same search twice, there's no
reason to pay for that twice.

Scoped to the process (a plain in-memory dict), not persisted to
disk — this is deliberately simple. A 10-minute default TTL is long
enough to cover repeat lookups within one agent run or one evaluation
session, without risking serving meaningfully stale data if the
process stays alive for hours.

Only successful results are cached — if the wrapped function raises
(including a rate-limit error that call_with_backoff in retry_utils.py
hasn't fully recovered from), nothing is cached, so a real retry on
the next call is still possible.
"""
import time
import functools


def ttl_cache(seconds: int = 600, maxsize: int = 256):
    """
    Decorator factory. `seconds` controls how long a cached result
    stays valid; `maxsize` bounds memory use by evicting the oldest
    entry once the cache is full (a simple approach — this project's
    call volume never approaches a size where a smarter eviction
    policy would matter).
    """
    def decorator(func):
        cache: dict = {}

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            now = time.time()

            if key in cache:
                cached_at, result = cache[key]
                if now - cached_at < seconds:
                    return result
                del cache[key]  # expired — fall through to a real call

            result = func(*args, **kwargs)

            if len(cache) >= maxsize:
                oldest_key = min(cache, key=lambda k: cache[k][0])
                del cache[oldest_key]
            cache[key] = (now, result)
            return result

        # Exposed for tests — lets a test reset cache state between
        # cases instead of needing distinct args every time.
        wrapper.cache_clear = lambda: cache.clear()
        wrapper.cache_info = lambda: {"size": len(cache)}
        return wrapper

    return decorator
