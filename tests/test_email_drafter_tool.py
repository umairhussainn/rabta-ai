"""
Tests for Tool 4 (draft_cold_email).

The Gemini LLM call is mocked throughout — no real key or API quota
needed to verify the tool's logic (prompt construction, error
handling, empty-response handling).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock
from tools.email_drafter_tool import draft_cold_email, PROMPT_TEMPLATE, _get_llm, _apply_signature


def test_missing_key_returns_clear_error():
    """Confirms a missing GEMINI_API_KEY fails with a clear, actionable message."""
    with patch("tools.email_drafter_tool.GEMINI_API_KEY", None):
        result = draft_cold_email.invoke({
            "company_name": "Taleemabad",
            "company_info": "EdTech platform serving students in Pakistan",
            "service_offering": "AI integration services",
            "sender_name": "",
        })
        assert "Missing required key" in result
        assert "GEMINI_API_KEY" in result
    print("PASS: missing Gemini key produces a clear, actionable message")


def test_insufficient_info_skipped_cleanly():
    """Confirms missing company_info doesn't attempt a doomed-to-be-generic draft."""
    with patch("tools.email_drafter_tool.GEMINI_API_KEY", "fake_key_for_test"):
        result = draft_cold_email.invoke({
            "company_name": "Taleemabad",
            "company_info": "",
            "service_offering": "AI integration services",
            "sender_name": "",
        })
        assert "Insufficient company information" in result
    print("PASS: insufficient company info skipped cleanly instead of drafting blind")


def test_successful_draft_returns_llm_content():
    """Confirms a successful LLM call returns the drafted email content directly."""
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = (
        "Hi Taleemabad team, I noticed your platform focuses on accessible "
        "EdTech for Pakistani students. We help companies like yours integrate "
        "AI-driven personalization. Would you be open to a quick call this week?"
    )
    mock_llm.invoke.return_value = mock_response

    with patch("tools.email_drafter_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_drafter_tool._get_llm", return_value=mock_llm):
            result = draft_cold_email.invoke({
                "company_name": "Taleemabad",
                "company_info": "EdTech platform serving students in Pakistan",
                "service_offering": "AI integration services",
                "sender_name": "",
            })
            assert "Taleemabad" in result
            assert "quick call" in result
    print("PASS: successful draft returns LLM-generated content")


def test_draft_handles_gemini_list_content_response():
    """
    Regression test for a real crash hit in live testing: Gemini
    sometimes returns response.content as a list of content blocks
    (each a dict with a "text" key, plus metadata like thought
    signatures) instead of a plain string. The old code called
    response.content.strip() directly, which raised "'list' object
    has no attribute 'strip'" the moment this shape appeared —
    confirmed live when drafting a CareCloud email failed with
    exactly that error.
    """
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [
        {"type": "text", "text": "Hi CareCloud team, impressive AI-driven healthcare platform. Want to chat?"},
    ]
    mock_llm.invoke.return_value = mock_response

    with patch("tools.email_drafter_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_drafter_tool._get_llm", return_value=mock_llm):
            result = draft_cold_email.invoke({
                "company_name": "CareCloud",
                "company_info": "Healthcare technology company building AI-driven clinical tools",
                "service_offering": "AI/ML engineering",
                "sender_name": "",
            })
            assert "CareCloud" in result
            assert "drafting failed" not in result.lower()
    print("PASS: list-shaped Gemini content no longer crashes the drafter — the exact live bug is fixed")


def test_llm_failure_handled_gracefully():
    """Confirms an LLM API failure (rate limit, network, etc.) doesn't crash the tool."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = Exception("API rate limit exceeded")

    with patch("tools.email_drafter_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_drafter_tool._get_llm", return_value=mock_llm):
            result = draft_cold_email.invoke({
                "company_name": "Maqsad",
                "company_info": "Learning app for Pakistani students",
                "service_offering": "AI integration services",
                "sender_name": "",
            })
            assert "drafting failed" in result.lower()
            assert "Maqsad" in result
    print("PASS: LLM call failure handled gracefully, doesn't crash the tool")


def test_empty_llm_response_handled():
    """Confirms an empty (but non-erroring) LLM response is caught rather than silently returned."""
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "   "
    mock_llm.invoke.return_value = mock_response

    with patch("tools.email_drafter_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_drafter_tool._get_llm", return_value=mock_llm):
            result = draft_cold_email.invoke({
                "company_name": "Sabaq Foundation",
                "company_info": "Nonprofit EdTech providing free video lessons",
                "service_offering": "AI integration services",
                "sender_name": "",
            })
            assert "empty content" in result.lower()
    print("PASS: empty LLM response caught and reported clearly")


def test_prompt_forces_specificity_requirement():
    """Confirms the prompt template itself explicitly demands company-specific content, not generic filler."""
    filled = PROMPT_TEMPLATE.format(
        company_name="Taleemabad",
        company_info="EdTech platform",
        service_offering="AI services",
        max_words=150,
    )
    assert "MUST reference something specific" in filled
    assert "generic email" in filled.lower()
    print("PASS: prompt template enforces specificity, not generic templating")


def test_rate_limit_error_is_retried_and_recovers():
    """
    Confirms a 429 from Gemini during drafting is retried rather than
    immediately treated as a failure — this is the exact failure mode
    hit live during real testing of this project (gemini-flash-latest
    RESOURCE_EXHAUSTED), so this test exists to prove the fix, not
    just describe it.
    """
    mock_llm = MagicMock()
    success_response = MagicMock()
    success_response.content = "Hi TestCo, great platform. Want to chat?"
    mock_llm.invoke.side_effect = [Exception("429 RESOURCE_EXHAUSTED: quota exceeded"), success_response]

    with patch("tools.email_drafter_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_drafter_tool._get_llm", return_value=mock_llm):
            with patch("retry_utils.time.sleep"):
                result = draft_cold_email.invoke({
                    "company_name": "TestCo",
                    "company_info": "A test company",
                    "service_offering": "AI services",
                    "sender_name": "",
                })
    assert "great platform" in result
    assert mock_llm.invoke.call_count == 2
    print("PASS: a 429 during drafting is retried and a subsequent success is used")


def test_get_llm_has_explicit_timeout():
    """Confirms the shared drafter/critic LLM factory also has an explicit timeout, not the SDK's unlimited default."""
    with patch("tools.email_drafter_tool.GEMINI_API_KEY", "fake_key_for_test"):
        llm = _get_llm()
    assert llm.timeout is not None
    assert llm.timeout == 60
    print("PASS: shared drafter/critic LLM factory has an explicit timeout set")


def test_invented_signoff_is_stripped():
    """
    Regression for a live run where a draft ended "Best, Alex": a
    sender name nobody provided. With no sender name, any trailing
    sign-off is removed and the email ends at the call to action.
    """
    draft = "Hi team, loved your doubt-solving feature.\n\nOpen to a chat next Tuesday?\n\nBest,\nAlex"
    assert _apply_signature(draft) == "Hi team, loved your doubt-solving feature.\n\nOpen to a chat next Tuesday?"
    print("PASS: an invented 'Best, Alex' sign-off is stripped when no sender name is given")


def test_real_sender_name_replaces_llm_signoff():
    """The user's real name replaces whatever multi-line sign-off the LLM wrote."""
    draft = "Hi team.\n\nOpen to a chat?\n\nWarm regards,\nAlex Khan\nGrowth Lead"
    assert _apply_signature(draft, "Ayesha Khan") == "Hi team.\n\nOpen to a chat?\n\nBest regards,\nAyesha Khan"
    print("PASS: the real sender name replaces the LLM's own sign-off")


def test_closing_words_mid_email_untouched():
    """'Thanks to...' in the body is not a sign-off and must survive."""
    draft = "Thanks to your platform, millions learn daily.\n\nOpen to a chat?"
    assert _apply_signature(draft) == draft
    print("PASS: closing words used mid-email are left alone")


def test_sender_name_flows_through_tool():
    """End to end through the @tool: sender_name ends up as the signature."""
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Hi Maqsad team, impressive reach.\n\nOpen to a quick call?\n\nCheers,\nAlex"
    mock_llm.invoke.return_value = mock_response
    with patch("tools.email_drafter_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch("tools.email_drafter_tool._get_llm", return_value=mock_llm):
            result = draft_cold_email.invoke({
                "company_name": "Maqsad",
                "company_info": "Test prep app",
                "service_offering": "AI services",
                "sender_name": "Ayesha Khan",
            })
    assert result.endswith("Best regards,\nAyesha Khan")
    assert "Alex" not in result
    print("PASS: sender_name passed to the tool becomes the signature")

def test_greeting_matches_the_recipient():
    """A person's inbox is greeted by name, a shared inbox as the team, and no recipient leaves the draft alone."""
    from unittest.mock import patch
    from tools.email_drafter_tool import _apply_greeting
    draft = "Hi TestCo team,\n\nYour LMS stands out."
    record = {"first_name": "Bilal"}
    with patch("tools.email_drafter_tool.get_email_record", side_effect=lambda e: record if e.startswith("bilal") else None):
        assert _apply_greeting(draft, "TestCo", "bilal@x.pk") == "Hi Bilal,\n\nYour LMS stands out."
        assert _apply_greeting("Your LMS stands out.", "TestCo", "info@x.pk") == draft
    assert _apply_greeting(draft, "TestCo") == draft
    print("PASS: the greeting matches the address the email goes to")


def test_revision_feedback_reaches_the_prompt():
    """Redrafting must tell the LLM what was wrong, or it can repeat the same mistake."""
    from unittest.mock import patch, MagicMock
    from tools.email_drafter_tool import _draft_raw
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "Hi"
    with patch("tools.email_drafter_tool._get_llm", return_value=mock_llm):
        _draft_raw("TestCo", "LMS", "AI", 'remove "rapid growth"')
    assert 'Fix this: remove "rapid growth"' in mock_llm.invoke.call_args.args[0]
    print("PASS: revision feedback is included in the redraft prompt")


if __name__ == "__main__":
    test_greeting_matches_the_recipient()
    test_revision_feedback_reaches_the_prompt()
    test_missing_key_returns_clear_error()
    test_insufficient_info_skipped_cleanly()
    test_successful_draft_returns_llm_content()
    test_llm_failure_handled_gracefully()
    test_empty_llm_response_handled()
    test_prompt_forces_specificity_requirement()
    test_rate_limit_error_is_retried_and_recovers()
    test_get_llm_has_explicit_timeout()
    test_draft_handles_gemini_list_content_response()
    test_invented_signoff_is_stripped()
    test_real_sender_name_replaces_llm_signoff()
    test_closing_words_mid_email_untouched()
    test_sender_name_flows_through_tool()
    print("\nAll tests passed.")
