"""
Tests for Tool 1 (search_pakistani_companies).

These run without a real SerpAPI key — they verify the logic we
control (query augmentation, error handling, graceful degradation)
using mocked HTTP responses. Once you have a real key, run
manual_test() at the bottom for a live sanity check.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock
import requests
from tools.search_tool import _build_pakistan_query, _search_companies_raw, search_pakistani_companies


def test_query_augmentation():
    """Confirms Pakistan-specific context gets added to the raw query."""
    q = _build_pakistan_query("EdTech startups in Lahore")
    assert "Pakistan" in q
    assert "site:*.pk" in q
    assert "linkedin.com/company" in q
    print("PASS: query augmentation includes Pakistan-specific context")


def test_missing_key_raises_clear_error():
    """Confirms a missing SERPAPI_KEY fails with a clear message, not a cryptic crash."""
    with patch("tools.search_tool.SERPAPI_KEY", None):
        result = search_pakistani_companies.invoke({"query": "fintech Karachi"})
        assert "Missing required key" in result
        assert "SERPAPI_KEY" in result
    print("PASS: missing key produces a clear, actionable message")


def test_successful_search_parses_results():
    """Confirms a successful API response gets parsed into the expected shape."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "organic_results": [
            {"title": "Taleemabad", "link": "https://taleemabad.com", "snippet": "EdTech platform in Pakistan"},
            {"title": "Maqsad", "link": "https://maqsad.io", "snippet": "Learning app for Pakistani students"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("tools.search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.search_tool.requests.get", return_value=mock_response):
            result = search_pakistani_companies.invoke({"query": "EdTech startups Lahore"})
            assert "Taleemabad" in result
            assert "Maqsad" in result
    print("PASS: successful response parses into company list")


def test_empty_results_handled_gracefully():
    """Confirms zero results returns a helpful message, not an empty/broken string."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"organic_results": []}
    mock_response.raise_for_status = MagicMock()

    with patch("tools.search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.search_tool.requests.get", return_value=mock_response):
            result = search_pakistani_companies.invoke({"query": "extremely obscure niche xyz123"})
            assert "No companies found" in result
    print("PASS: empty results handled gracefully")


def test_network_failure_handled_gracefully():
    """Confirms a network/API failure doesn't crash the tool."""
    import requests as requests_module

    with patch("tools.search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.search_tool.requests.get", side_effect=requests_module.exceptions.Timeout("timed out")):
            result = search_pakistani_companies.invoke({"query": "fintech Karachi"})
            assert "Search failed" in result
    print("PASS: network failure handled gracefully")


def manual_test():
    """
    Run this once you have a real SERPAPI_KEY in .env, to sanity-check
    against the live API. Not run automatically.
    """
    result = search_pakistani_companies.invoke({"query": "fintech startups in Karachi"})
    print(result)


def test_rate_limit_error_is_retried_and_recovers():
    """
    Confirms a 429 response is actually retried, not just that
    call_with_backoff works in isolation (tested separately in
    test_retry_utils.py). This specifically proves the retry boundary
    correctly wraps BOTH requests.get() and response.raise_for_status()
    together — a 429 status only becomes an exception once
    raise_for_status() runs, so wrapping requests.get() alone would
    silently not retry at all.
    """
    rate_limited_response = MagicMock()
    rate_limited_response.raise_for_status.side_effect = requests.exceptions.HTTPError("429 Client Error: Too Many Requests")

    success_response = MagicMock()
    success_response.raise_for_status = MagicMock()
    success_response.json.return_value = {
        "organic_results": [{"title": "Recovered Co", "link": "https://recovered.pk", "snippet": "test"}]
    }

    with patch("tools.search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.search_tool.requests.get", side_effect=[rate_limited_response, success_response]):
            with patch("retry_utils.time.sleep"):
                result = search_pakistani_companies.invoke({"query": "fintech Lahore"})
    assert "Recovered Co" in result
    print("PASS: a 429 response is retried and a subsequent success is used")


def test_caching_avoids_a_second_identical_api_call():
    """Confirms _search_companies_raw is cached — an identical repeat call should only hit the API once."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"organic_results": []}
    mock_response.raise_for_status = MagicMock()

    with patch("tools.search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.search_tool.requests.get", return_value=mock_response) as mock_get:
            # A query unique to this test only — a shared cache means
            # reusing another test's args here would let this test
            # pass without actually proving anything.
            search_pakistani_companies.invoke({"query": "unique caching proof query xyz"})
            search_pakistani_companies.invoke({"query": "unique caching proof query xyz"})
            assert mock_get.call_count == 1
    print("PASS: an identical repeat search is served from cache, not a second API call")


if __name__ == "__main__":
    test_query_augmentation()
    test_missing_key_raises_clear_error()
    test_successful_search_parses_results()
    test_empty_results_handled_gracefully()
    test_network_failure_handled_gracefully()
    test_rate_limit_error_is_retried_and_recovers()
    test_caching_avoids_a_second_identical_api_call()
    print("\nAll tests passed.")
