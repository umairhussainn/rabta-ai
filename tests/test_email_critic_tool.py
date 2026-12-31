"""
Tests for Tool 7 (critique_email).

The Gemini call is mocked throughout — no real key or API quota
needed. Word-count checking is tested directly since it's the one
deterministic (non-LLM) part of this tool.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock
from tools.email_critic_tool import (
    critique_email,
    _check_word_count,
    _parse_critique_response,
    _critique_raw,
)


def test_word_count_check_deterministic():
    """Confirms word count is checked by counting, not by an LLM guess."""
    short_email = "Hi there, quick note about your company. Interested in a call?"
    long_email = " ".join(["word"] * 200)
    assert _check_word_count(short_email, max_words=150) is True
    assert _check_word_count(long_email, max_words=150) is False
    print("PASS: word count checked deterministically, not via LLM")


def test_parse_critique_response_handles_plain_json():
    """Confirms a clean JSON response parses correctly."""
    raw = '{"mentions_specifics": true, "single_clear_cta": true, "sounds_generic": false, "unsupported_claims": [], "feedback": "looks good"}'
    result = _parse_critique_response(raw)
    assert result["mentions_specifics"] is True
    assert result["sounds_generic"] is False
    print("PASS: plain JSON response parsed correctly")


def test_parse_critique_response_strips_markdown_fences():
    """Confirms JSON wrapped in ```json fences (a common model habit) still parses."""
    raw = '```json\n{"mentions_specifics": false, "single_clear_cta": true, "sounds_generic": true, "unsupported_claims": [], "feedback": "too generic"}\n```'
    result = _parse_critique_response(raw)
    assert result["mentions_specifics"] is False
    assert result["sounds_generic"] is True
    print("PASS: markdown-fenced JSON response correctly stripped and parsed")


def test_parse_critique_response_raises_on_missing_fields():
    """Confirms a response missing required fields raises rather than silently passing incomplete data through."""
    raw = '{"mentions_specifics": true}'
    try:
        _parse_critique_response(raw)
        assert False, "Expected ValueError for incomplete response"
    except ValueError:
        pass
    print("PASS: incomplete critique response raises instead of silently passing bad data")


def test_missing_key_treated_as_pass_not_blocked():
    """Confirms a missing GEMINI_API_KEY doesn't block the draft — critique is skipped, treated as passing."""
    with patch("tools.email_critic_tool.GEMINI_API_KEY", None):
        result = critique_email.invoke({
            "draft_email": "Some draft",
            "company_name": "TestCo",
            "company_info": "does testing",
        })
        assert "PASSES" in result
        assert "Missing required key" in result
    print("PASS: missing key treated as pass rather than blocking the draft")


def test_empty_draft_needs_revision():
    """Confirms an empty draft is flagged for revision without even attempting a critique call."""
    with patch("tools.email_critic_tool.GEMINI_API_KEY", "fake_key_for_test"):
        result = critique_email.invoke({
            "draft_email": "",
            "company_name": "TestCo",
            "company_info": "does testing",
        })
        assert "NEEDS REVISION" in result
    print("PASS: empty draft flagged for revision without an API call")


def test_passing_draft_returns_passes_verdict():
    """Confirms a draft that passes all checks returns a clear PASSES verdict."""
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = (
        '{"mentions_specifics": true, "single_clear_cta": true, "sounds_generic": false, "unsupported_claims": [], '
        '"feedback": "references their EdTech platform specifically"}'
    )
    mock_llm.invoke.return_value = mock_response

    with patch("tools.email_critic_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_critic_tool._get_llm", return_value=mock_llm):
            result = critique_email.invoke({
                "draft_email": "Hi Taleemabad team, love your EdTech platform. Want to chat?",
                "company_name": "Taleemabad",
                "company_info": "EdTech platform in Pakistan",
            })
            assert "PASSES" in result
            assert "NEEDS REVISION" not in result
    print("PASS: a draft that passes all checks returns a PASSES verdict")


def test_failing_draft_returns_needs_revision_with_feedback():
    """Confirms a draft that fails a check returns NEEDS REVISION with actionable feedback."""
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = (
        '{"mentions_specifics": false, "single_clear_cta": true, "sounds_generic": true, "unsupported_claims": [], '
        '"feedback": "could be sent to any company, no specific reference"}'
    )
    mock_llm.invoke.return_value = mock_response

    with patch("tools.email_critic_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_critic_tool._get_llm", return_value=mock_llm):
            result = critique_email.invoke({
                "draft_email": "Hi there, we offer great services. Want to chat?",
                "company_name": "Taleemabad",
                "company_info": "EdTech platform in Pakistan",
            })
            assert "NEEDS REVISION" in result
            assert "doesn't reference anything specific" in result or "generic" in result
    print("PASS: a failing draft returns NEEDS REVISION with actionable feedback")


def test_critique_call_failure_falls_back_to_passes():
    """Confirms a broken critique call (API error, bad JSON) never blocks the draft — falls back to PASSES."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = Exception("API timeout")

    with patch("tools.email_critic_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_critic_tool._get_llm", return_value=mock_llm):
            result = critique_email.invoke({
                "draft_email": "Hi Taleemabad team, great platform. Want to chat?",
                "company_name": "Taleemabad",
                "company_info": "EdTech platform",
            })
            assert "PASSES" in result
            assert "critique call failed" in result
    print("PASS: a broken critique call falls back to PASSES rather than blocking the draft")


def test_word_count_failure_alone_triggers_revision():
    """Confirms an over-length draft fails critique even if the subjective checks all pass."""
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = (
        '{"mentions_specifics": true, "single_clear_cta": true, "sounds_generic": false, "unsupported_claims": [], "feedback": "good content"}'
    )
    mock_llm.invoke.return_value = mock_response

    long_draft = "Hi Taleemabad team, " + " ".join(["word"] * 200) + " Want to chat?"

    with patch("tools.email_critic_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_critic_tool._get_llm", return_value=mock_llm):
            result = critique_email.invoke({
                "draft_email": long_draft,
                "company_name": "Taleemabad",
                "company_info": "EdTech platform",
            })
            assert "NEEDS REVISION" in result
            assert "150 words" in result
    print("PASS: an over-length draft fails critique even when subjective checks pass")


def test_critique_handles_gemini_list_content_response():
    """
    Proactive regression test — the same bug confirmed live in
    tools/email_drafter_tool.py (Gemini returning content as a list of
    blocks instead of a plain string, crashing a direct .strip() call)
    exists in exactly the same shape here, just not yet triggered live.
    Fixed here before it was ever hit, using the same shared
    extract_text() helper.
    """
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [
        {"type": "text", "text": '{"mentions_specifics": true, "single_clear_cta": true, "sounds_generic": false, "unsupported_claims": [], "feedback": "looks good"}'},
    ]
    mock_llm.invoke.return_value = mock_response

    with patch("tools.email_critic_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_critic_tool._get_llm", return_value=mock_llm):
            result = critique_email.invoke({
                "draft_email": "Hi TestCo, great platform. Want to chat?",
                "company_name": "TestCo",
                "company_info": "A test company",
            })
            assert "PASSES" in result
            assert "critique call failed" not in result.lower()
    print("PASS: list-shaped Gemini content no longer crashes the critic — fixed proactively before ever hit live")

def _verdict(draft, claims="[]"):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = (
        '{"mentions_specifics": true, "single_clear_cta": true, "sounds_generic": false, '
        '"unsupported_claims": ' + claims + ', "feedback": ""}'
    )
    with patch("tools.email_critic_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_critic_tool._get_llm", return_value=mock_llm):
            return critique_email.invoke({"draft_email": draft, "company_name": "TestCo", "company_info": "Runs an LMS"})


def test_unsupported_claim_needs_revision():
    """A claim the research doesn't back ("your rapid growth", from a live run) must fail and be quoted back."""
    result = _verdict("Given your rapid growth, want to chat?", '["your rapid growth"]')
    assert "NEEDS REVISION" in result and "your rapid growth" in result
    print("PASS: an unsupported claim triggers revision and is quoted in the feedback")


def test_false_familiarity_caught_even_if_llm_misses_it():
    """The exact live phrase is caught in code when the LLM reviewer reports nothing."""
    for phrase in ("I’ve been following how you teach.", "We've long admired your LMS.", "I'm a big fan of your LMS."):
        assert "NEEDS REVISION" in _verdict(phrase + " Want to chat?"), phrase
    assert _verdict("Your LMS helps schools. The following idea may help. Want to chat?").startswith("PASSES")
    print("PASS: false familiarity is caught without relying on the LLM")


if __name__ == "__main__":
    test_unsupported_claim_needs_revision()
    test_false_familiarity_caught_even_if_llm_misses_it()
    test_word_count_check_deterministic()
    test_parse_critique_response_handles_plain_json()
    test_parse_critique_response_strips_markdown_fences()
    test_parse_critique_response_raises_on_missing_fields()
    test_missing_key_treated_as_pass_not_blocked()
    test_empty_draft_needs_revision()
    test_passing_draft_returns_passes_verdict()
    test_failing_draft_returns_needs_revision_with_feedback()
    test_critique_call_failure_falls_back_to_passes()
    test_word_count_failure_alone_triggers_revision()
    test_critique_handles_gemini_list_content_response()
    print("\nAll tests passed.")
