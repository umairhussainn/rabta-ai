"""
Tests for Tool 3 (find_company_email).

Uses mocked Hunter.io responses — no real network calls or quota
spent. Pattern-guessing logic needs no key at all, so those tests
run for real with no mocking required.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock
import requests
from tools.email_finder_tool import find_company_email, _guess_emails


def test_pattern_guessing_strips_protocol_and_slashes():
    """Confirms domain input works whether it's a bare domain or a full URL."""
    guesses_bare = _guess_emails("taleemabad.com")
    guesses_url = _guess_emails("https://taleemabad.com/")
    assert guesses_bare == guesses_url
    assert "info@taleemabad.com" in guesses_bare
    assert "contact@taleemabad.com" in guesses_bare
    print("PASS: pattern guessing normalizes domain input consistently")


def test_pattern_guessing_includes_hr_and_careers():
    """Confirms hr@ and careers@ are included — needed for job/internship outreach, not just B2B sales."""
    guesses = _guess_emails("softwarehouse.pk")
    assert "hr@softwarehouse.pk" in guesses
    assert "careers@softwarehouse.pk" in guesses
    print("PASS: pattern guessing includes hr@ and careers@ for job/internship outreach")


def test_no_domain_provided():
    """Confirms an empty domain input is rejected clearly, not crashed on."""
    result = find_company_email.invoke({"domain": ""})
    assert "No domain provided" in result
    print("PASS: empty domain input handled clearly")


def test_missing_hunter_key_falls_back_to_guesses():
    """Confirms the tool still works with zero keys, using pattern guesses only."""
    with patch("tools.email_finder_tool.HUNTER_API_KEY", None):
        result = find_company_email.invoke({"domain": "maqsad.io"})
        assert "Unverified pattern guesses" in result
        assert "info@maqsad.io" in result
        assert "HUNTER_API_KEY not set" in result
    print("PASS: missing Hunter.io key falls back to guesses, tool still works")


def test_hunter_success_returns_verified_emails():
    """Confirms a successful Hunter.io response is preferred over guesses."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "data": {
            "emails": [
                {"value": "founder@edtech-example.pk", "confidence": 92},
                {"value": "info@taleemabad.com", "confidence": 75},
            ]
        }
    }
    mock_response.raise_for_status = MagicMock()

    with patch("tools.email_finder_tool.HUNTER_API_KEY", "fake_key_for_test"):
        with patch("tools.email_finder_tool.requests.get", return_value=mock_response):
            result = find_company_email.invoke({"domain": "taleemabad.com"})
            assert "founder@edtech-example.pk" in result
            assert "92%" in result
            assert "Email(s) found via Hunter.io" in result
    print("PASS: Hunter.io verified results preferred over guesses")


def test_hunter_no_data_falls_back_to_guesses():
    """Confirms an empty Hunter.io response (domain not in their data) falls back to guesses."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"data": {"emails": []}}
    mock_response.raise_for_status = MagicMock()

    with patch("tools.email_finder_tool.HUNTER_API_KEY", "fake_key_for_test"):
        with patch("tools.email_finder_tool.requests.get", return_value=mock_response):
            result = find_company_email.invoke({"domain": "tiny-startup.pk"})
            assert "Unverified pattern guesses" in result
    print("PASS: empty Hunter.io data falls back to guesses")


def test_hunter_api_failure_falls_back_to_guesses():
    """Confirms a Hunter.io outage/quota error doesn't crash the tool — falls back to guesses."""
    with patch("tools.email_finder_tool.HUNTER_API_KEY", "fake_key_for_test"):
        with patch("tools.email_finder_tool.requests.get", side_effect=requests.exceptions.Timeout("timed out")):
            result = find_company_email.invoke({"domain": "somecompany.pk"})
            assert "Unverified pattern guesses" in result
    print("PASS: Hunter.io API failure falls back to guesses without crashing")


def test_rate_limit_error_is_retried_and_recovers():
    """
    Confirms a 429 from Hunter.io is retried and a subsequent success
    is used, rather than immediately falling back to pattern guesses.
    Falling back to guesses is still the correct behavior for a
    genuine, non-transient failure — but a transient rate limit
    deserves a retry first, since a verified email is more valuable
    than a guess.
    """
    rate_limited_response = MagicMock()
    rate_limited_response.raise_for_status.side_effect = requests.exceptions.HTTPError("429 Too Many Requests")

    success_response = MagicMock()
    success_response.raise_for_status = MagicMock()
    success_response.json.return_value = {
        "data": {"emails": [{"value": "founder@edtech-example.pk", "confidence": 90}]}
    }

    with patch("tools.email_finder_tool.HUNTER_API_KEY", "fake_key_for_test"):
        with patch("tools.email_finder_tool.requests.get", side_effect=[rate_limited_response, success_response]):
            with patch("retry_utils.time.sleep"):
                # A distinct domain from other tests in this file is
                # required — a shared cache would otherwise let this
                # test silently pass by reusing another test's cached
                # result instead of actually exercising the retry path.
                result = find_company_email.invoke({"domain": "retrytest.pk"})
    assert "founder@edtech-example.pk" in result
    assert "Email(s) found via Hunter.io" in result
    print("PASS: a 429 from Hunter.io is retried and a subsequent success is used")


def test_caching_avoids_a_second_identical_hunter_call():
    """Confirms _hunter_domain_search is cached — an identical repeat lookup should only hit Hunter.io once."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"data": {"emails": []}}
    mock_response.raise_for_status = MagicMock()

    with patch("tools.email_finder_tool.HUNTER_API_KEY", "fake_key_for_test"):
        with patch("tools.email_finder_tool.requests.get", return_value=mock_response) as mock_get:
            # A domain unique to this test only, to avoid any
            # collision with other tests' cached results in this file.
            find_company_email.invoke({"domain": "unique-caching-proof-domain.pk"})
            find_company_email.invoke({"domain": "unique-caching-proof-domain.pk"})
            assert mock_get.call_count == 1
    print("PASS: an identical repeat lookup is served from cache, not a second Hunter.io call")

def test_only_hunter_valid_status_counts_as_verified():
    """A high confidence score alone isn't verification; valid ranks first and invalid is dropped."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"data": {"emails": [
        {"value": "bilal@status-test.pk", "confidence": 79, "type": "personal", "first_name": "Bilal",
         "verification": {"status": "accept_all"}},
        {"value": "old@status-test.pk", "confidence": 95, "verification": {"status": "invalid"}},
        {"value": "info@status-test.pk", "confidence": 60, "type": "generic", "verification": {"status": "valid"}},
        {"value": "none@status-test.pk", "confidence": None, "verification": None},
    ]}}
    with patch("tools.email_finder_tool.HUNTER_API_KEY", "fake_key_for_test"):
        with patch("tools.email_finder_tool.requests.get", return_value=mock_response):
            result = find_company_email.invoke({"domain": "status-test.pk"})
    assert "bilal@status-test.pk (not verified, confidence: 79%)" in result
    assert "info@status-test.pk (verified, confidence: 60%)" in result
    assert result.index("info@") < result.index("bilal@")
    assert "old@status-test.pk" not in result
    print("PASS: only Hunter's 'valid' status is reported as verified")


if __name__ == "__main__":
    test_only_hunter_valid_status_counts_as_verified()
    test_pattern_guessing_strips_protocol_and_slashes()
    test_pattern_guessing_includes_hr_and_careers()
    test_no_domain_provided()
    test_missing_hunter_key_falls_back_to_guesses()
    test_hunter_success_returns_verified_emails()
    test_hunter_no_data_falls_back_to_guesses()
    test_hunter_api_failure_falls_back_to_guesses()
    test_rate_limit_error_is_retried_and_recovers()
    test_caching_avoids_a_second_identical_hunter_call()
    print("\nAll tests passed.")
