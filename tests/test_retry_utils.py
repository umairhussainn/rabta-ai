"""
Tests for retry_utils.py.

time.sleep is patched throughout so these run instantly instead of
actually waiting through backoff delays.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock
from retry_utils import (
    is_quota_error, call_with_backoff, is_transient_server_error,
    is_daily_quota_error, is_retryable_error, is_transient_network_error,
)


def test_is_quota_error_detects_common_phrasings():
    """Confirms rate-limit errors from different providers' wording are all detected."""
    assert is_quota_error(Exception("429 RESOURCE_EXHAUSTED: quota exceeded")) is True
    assert is_quota_error(Exception("Rate limit exceeded, please retry")) is True
    assert is_quota_error(Exception("HTTP 429 Too Many Requests")) is True
    print("PASS: quota errors detected across different phrasings")


def test_is_quota_error_rejects_other_failures():
    """Confirms non-rate-limit errors are correctly NOT flagged as retryable."""
    assert is_quota_error(Exception("Connection timed out")) is False
    assert is_quota_error(Exception("models/foo is not found")) is False
    assert is_quota_error(Exception("401 Unauthorized")) is False
    print("PASS: non-rate-limit errors correctly not flagged as retryable")


def test_call_with_backoff_returns_result_on_first_success():
    """Confirms a successful call on the first attempt doesn't sleep or retry at all."""
    func = MagicMock(return_value="ok")
    with patch("retry_utils.time.sleep") as mock_sleep:
        result = call_with_backoff(func, "arg1", key="val")
        assert result == "ok"
        func.assert_called_once_with("arg1", key="val")
        mock_sleep.assert_not_called()
    print("PASS: a successful first attempt returns immediately, no sleep or retry")


def test_call_with_backoff_retries_on_quota_error_then_succeeds():
    """Confirms a quota error is retried and a subsequent success is returned."""
    func = MagicMock(side_effect=[Exception("429 RESOURCE_EXHAUSTED"), "recovered"])
    with patch("retry_utils.time.sleep") as mock_sleep:
        result = call_with_backoff(func, max_attempts=3)
        assert result == "recovered"
        assert func.call_count == 2
        mock_sleep.assert_called_once()
    print("PASS: quota error retried once, second attempt succeeds")


def test_call_with_backoff_raises_immediately_on_non_quota_error():
    """Confirms a non-rate-limit error is raised on the first attempt, never retried."""
    func = MagicMock(side_effect=Exception("models/foo is not found"))
    with patch("retry_utils.time.sleep") as mock_sleep:
        try:
            call_with_backoff(func, max_attempts=3)
            assert False, "Expected the exception to propagate"
        except Exception as e:
            assert "not found" in str(e)
        assert func.call_count == 1
        mock_sleep.assert_not_called()
    print("PASS: non-quota error raised immediately, no wasted retries")


def test_call_with_backoff_raises_after_exhausting_attempts():
    """Confirms repeated quota errors eventually raise once max_attempts is exhausted."""
    func = MagicMock(side_effect=Exception("429 quota exceeded"))
    with patch("retry_utils.time.sleep"):
        try:
            call_with_backoff(func, max_attempts=3)
            assert False, "Expected the exception to propagate after exhausting attempts"
        except Exception as e:
            assert "quota" in str(e).lower()
        assert func.call_count == 3
    print("PASS: quota error raised after exhausting all retry attempts")


def test_call_with_backoff_uses_exponential_delay():
    """Confirms the delay between attempts actually grows (exponential), not constant."""
    func = MagicMock(side_effect=[Exception("429"), Exception("429"), "ok"])
    with patch("retry_utils.time.sleep") as mock_sleep:
        call_with_backoff(func, max_attempts=3, base_delay=2.0)
        delays = [call.args[0] for call in mock_sleep.call_args_list]
        assert delays == [2.0, 4.0]
    print("PASS: retry delay grows exponentially (2s, 4s), not constant")


def test_transient_server_error_detects_the_real_503_from_live_testing():
    """The exact 503 hit live: 'This model is currently experiencing high demand'."""
    real = Exception("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand. Spikes in demand are usually temporary.', 'status': 'UNAVAILABLE'}}")
    assert is_transient_server_error(real) is True
    assert is_quota_error(real) is False
    assert is_transient_server_error(Exception("502 Bad Gateway")) is True
    assert is_transient_server_error(Exception("models/foo is not found")) is False
    assert is_transient_server_error(Exception("401 Unauthorized")) is False
    print("PASS: the real 503 'high demand' error is classified as transient, not as a quota error")


def test_daily_quota_is_not_retried_but_per_minute_limits_are():
    """Waiting seconds can't fix a per-DAY cap, so it must not be retried; a plain 429 still is."""
    daily = Exception("429 RESOURCE_EXHAUSTED. quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    per_minute = Exception("429 RESOURCE_EXHAUSTED. Please retry in 11s")
    assert is_daily_quota_error(daily) is True
    assert is_retryable_error(daily) is False
    assert is_retryable_error(per_minute) is True
    print("PASS: daily quota errors are not retried, per-minute rate limits are")


def test_call_with_backoff_retries_a_transient_503_then_succeeds():
    """Confirms a 503 (not just a 429) now gets retried — the live crash this fixes."""
    func = MagicMock(side_effect=[Exception("503 UNAVAILABLE: high demand"), "recovered"])
    with patch("retry_utils.time.sleep"):
        assert call_with_backoff(func, max_attempts=3) == "recovered"
    assert func.call_count == 2
    print("PASS: a transient 503 is retried and a later success is returned")


def test_call_with_backoff_fails_fast_on_daily_quota():
    """Confirms a daily-quota error is raised immediately with no pointless waiting."""
    func = MagicMock(side_effect=Exception("429 quota. GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
    with patch("retry_utils.time.sleep") as mock_sleep:
        try:
            call_with_backoff(func, max_attempts=3)
            assert False, "expected the daily-quota error to propagate"
        except Exception:
            pass
    assert func.call_count == 1
    mock_sleep.assert_not_called()
    print("PASS: a daily-quota error fails fast without wasted retries")


def test_dropped_connection_from_live_testing_is_a_transient_network_error():
    """The exact exception that killed a live run: httpx.RemoteProtocolError 'Server disconnected without sending a response.'"""
    import httpx
    real = httpx.RemoteProtocolError("Server disconnected without sending a response.")
    assert is_transient_network_error(real) is True
    assert is_retryable_error(real) is True
    # Other members of the same failure class are caught by TYPE, not by message wording.
    assert is_transient_network_error(httpx.ConnectError("anything at all")) is True
    assert is_transient_network_error(httpx.ReadTimeout("whatever")) is True
    assert is_transient_network_error(ConnectionResetError("boom")) is True
    print("PASS: the exact dropped-connection error from live testing, and its whole class, are retryable")


def test_network_error_wrapped_inside_another_exception_is_still_detected():
    """Libraries often wrap the real network error; the cause chain must be inspected."""
    import httpx
    try:
        try:
            raise httpx.RemoteProtocolError("Server disconnected")
        except Exception as inner:
            raise RuntimeError("Error calling model") from inner
    except RuntimeError as wrapped:
        assert is_transient_network_error(wrapped) is True
    print("PASS: a network error wrapped inside another exception is still recognised")


def test_unrelated_errors_are_not_treated_as_network_errors():
    """Permanent failures must still fail fast — no wasted retries on a bad key or model name."""
    assert is_transient_network_error(Exception("models/foo is not found")) is False
    assert is_transient_network_error(ValueError("bad input")) is False
    assert is_transient_network_error(Exception("401 Unauthorized")) is False
    print("PASS: permanent errors are not mistaken for transient network failures")


def test_call_with_backoff_retries_a_dropped_connection_then_succeeds():
    """Confirms the live crash is fixed at the retry layer."""
    import httpx
    func = MagicMock(side_effect=[httpx.RemoteProtocolError("Server disconnected without sending a response."), "recovered"])
    with patch("retry_utils.time.sleep"):
        assert call_with_backoff(func, max_attempts=3) == "recovered"
    assert func.call_count == 2
    print("PASS: a dropped connection is retried and a later success is returned")


if __name__ == "__main__":
    test_is_quota_error_detects_common_phrasings()
    test_is_quota_error_rejects_other_failures()
    test_call_with_backoff_returns_result_on_first_success()
    test_call_with_backoff_retries_on_quota_error_then_succeeds()
    test_call_with_backoff_raises_immediately_on_non_quota_error()
    test_call_with_backoff_raises_after_exhausting_attempts()
    test_call_with_backoff_uses_exponential_delay()
    test_transient_server_error_detects_the_real_503_from_live_testing()
    test_daily_quota_is_not_retried_but_per_minute_limits_are()
    test_call_with_backoff_retries_a_transient_503_then_succeeds()
    test_call_with_backoff_fails_fast_on_daily_quota()
    test_dropped_connection_from_live_testing_is_a_transient_network_error()
    test_network_error_wrapped_inside_another_exception_is_still_detected()
    test_unrelated_errors_are_not_treated_as_network_errors()
    test_call_with_backoff_retries_a_dropped_connection_then_succeeds()
    print("\nAll tests passed.")
