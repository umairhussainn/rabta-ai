"""
Tests for cache.py (ttl_cache decorator).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from unittest.mock import MagicMock
from cache import ttl_cache


def test_repeated_call_with_same_args_hits_cache():
    """Confirms a second call with identical args returns the cached result without calling the underlying function again."""
    underlying = MagicMock(return_value="result")

    @ttl_cache(seconds=60)
    def cached_fn(x):
        return underlying(x)

    assert cached_fn("same") == "result"
    assert cached_fn("same") == "result"
    underlying.assert_called_once_with("same")
    print("PASS: repeated call with identical args hits the cache, doesn't call the function again")


def test_different_args_are_not_cached_together():
    """Confirms different arguments produce independent cache entries, not a false cache hit."""
    underlying = MagicMock(side_effect=lambda x: f"result-{x}")

    @ttl_cache(seconds=60)
    def cached_fn(x):
        return underlying(x)

    assert cached_fn("a") == "result-a"
    assert cached_fn("b") == "result-b"
    assert underlying.call_count == 2
    print("PASS: different arguments produce independent cache entries")


def test_cache_expires_after_ttl():
    """Confirms an entry past its TTL triggers a real re-call, not a stale cached result."""
    underlying = MagicMock(side_effect=["first", "second"])

    @ttl_cache(seconds=0.05)
    def cached_fn(x):
        return underlying(x)

    assert cached_fn("x") == "first"
    time.sleep(0.1)
    assert cached_fn("x") == "second"
    assert underlying.call_count == 2
    print("PASS: cache entry expires after its TTL and triggers a fresh call")


def test_kwargs_included_in_cache_key():
    """Confirms calls with different kwargs are treated as distinct, not collapsed into one cache entry."""
    underlying = MagicMock(side_effect=lambda x, recency="week": f"{x}-{recency}")

    @ttl_cache(seconds=60)
    def cached_fn(x, recency="week"):
        return underlying(x, recency=recency)

    assert cached_fn("internships", recency="week") == "internships-week"
    assert cached_fn("internships", recency="month") == "internships-month"
    assert underlying.call_count == 2
    print("PASS: different kwargs produce distinct cache entries")


def test_exceptions_are_never_cached():
    """Confirms a raised exception is never cached — the next call should genuinely retry, not replay the same failure."""
    underlying = MagicMock(side_effect=[Exception("fails"), "recovered"])

    @ttl_cache(seconds=60)
    def cached_fn(x):
        return underlying(x)

    try:
        cached_fn("x")
        assert False, "expected the first call to raise"
    except Exception:
        pass

    assert cached_fn("x") == "recovered"
    assert underlying.call_count == 2
    print("PASS: an exception is never cached, the next call genuinely retries")


def test_maxsize_evicts_oldest_entry():
    """Confirms the cache respects maxsize by evicting the oldest entry rather than growing unbounded."""
    underlying = MagicMock(side_effect=lambda x: f"result-{x}")

    @ttl_cache(seconds=60, maxsize=2)
    def cached_fn(x):
        return underlying(x)

    cached_fn("a")
    time.sleep(0.01)
    cached_fn("b")
    time.sleep(0.01)
    cached_fn("c")  # should evict "a", the oldest

    assert cached_fn.cache_info()["size"] == 2
    cached_fn("a")  # "a" was evicted, so this must call the function again
    assert underlying.call_count == 4  # a, b, c, a-again
    print("PASS: maxsize is respected via oldest-entry eviction")


def test_cache_clear_resets_state():
    """Confirms cache_clear() actually empties the cache."""
    underlying = MagicMock(return_value="result")

    @ttl_cache(seconds=60)
    def cached_fn(x):
        return underlying(x)

    cached_fn("x")
    assert cached_fn.cache_info()["size"] == 1
    cached_fn.cache_clear()
    assert cached_fn.cache_info()["size"] == 0
    print("PASS: cache_clear() resets cache state")


if __name__ == "__main__":
    test_repeated_call_with_same_args_hits_cache()
    test_different_args_are_not_cached_together()
    test_cache_expires_after_ttl()
    test_kwargs_included_in_cache_key()
    test_exceptions_are_never_cached()
    test_maxsize_evicts_oldest_entry()
    test_cache_clear_resets_state()
    print("\nAll tests passed.")
