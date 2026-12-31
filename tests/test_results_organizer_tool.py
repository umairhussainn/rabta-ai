"""
Tests for Tool 5 (organize_results).

No network calls or API keys involved at all — this tool is pure
data validation and formatting, so every test runs for real, no
mocking needed.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from tools.results_organizer_tool import organize_results, CompanyResult


def test_full_valid_batch_formats_correctly():
    """Confirms a complete list of well-formed entries formats cleanly with all fields."""
    data = [
        {
            "company_name": "Taleemabad",
            "website": "https://taleemabad.com",
            "email": "founder@edtech-example.pk",
            "email_verified": True,
            "company_summary": "EdTech platform serving students across Pakistan",
            "draft_email": "Hi Taleemabad team, ...",
        },
        {
            "company_name": "Maqsad",
            "website": "https://maqsad.io",
            "email": "info@maqsad.io",
            "email_verified": False,
            "company_summary": "Learning app for Pakistani students",
            "draft_email": "Hi Maqsad team, ...",
        },
    ]
    result = organize_results.invoke({"raw_results": json.dumps(data)})
    assert "Taleemabad" in result
    assert "Maqsad" in result
    # Neither address came from Hunter.io, so the agent's own flag is not trusted.
    assert result.count("(not verified)") == 2
    assert "---" in result
    print("PASS: full valid batch formats with both companies and honest email labels")


def test_single_object_input_treated_as_one_item_batch():
    """Confirms passing a single JSON object (not wrapped in a list) still works."""
    data = {"company_name": "Sabaq Foundation", "company_summary": "Free video lessons nonprofit"}
    result = organize_results.invoke({"raw_results": json.dumps(data)})
    assert "Sabaq Foundation" in result
    print("PASS: single object input handled as a one-item batch")


def test_missing_optional_fields_get_defaults():
    """Confirms entries with only company_name filled in still produce a clean, complete block."""
    data = [{"company_name": "Tiny Startup"}]
    result = organize_results.invoke({"raw_results": json.dumps(data)})
    assert "Tiny Startup" in result
    assert "Not found" in result  # default for website/email
    assert "No summary available" in result
    assert "No draft generated" in result
    print("PASS: missing optional fields fall back to sensible defaults")


def test_entry_missing_company_name_skipped_not_fatal():
    """Confirms one bad entry (missing required company_name) is skipped, not a fatal error for the whole batch."""
    data = [
        {"company_name": "Valid Co", "company_summary": "A real company"},
        {"website": "https://no-name.pk"},  # missing required company_name
    ]
    result = organize_results.invoke({"raw_results": json.dumps(data)})
    assert "Valid Co" in result
    assert "Skipped" in result
    print("PASS: entry missing required field skipped with a note, valid entries still returned")


def test_invalid_json_reported_clearly():
    """Confirms malformed JSON input produces a clear error instead of an unhandled exception."""
    result = organize_results.invoke({"raw_results": "{not valid json"})
    assert "invalid JSON" in result
    print("PASS: invalid JSON input reported clearly")


def test_empty_input_reported_clearly():
    """Confirms empty input string is handled without attempting to parse."""
    result = organize_results.invoke({"raw_results": ""})
    assert "No results provided" in result
    print("PASS: empty input handled clearly")


def test_non_list_non_dict_json_rejected():
    """Confirms JSON that parses but isn't a list/object (e.g. a bare string or number) is rejected clearly."""
    result = organize_results.invoke({"raw_results": json.dumps("just a string")})
    assert "Could not organize results" in result
    print("PASS: valid-but-wrong-shape JSON rejected clearly")

def test_email_label_comes_from_hunter_not_the_agent():
    """The label must follow Hunter's record even when the agent claims otherwise."""
    from unittest.mock import patch
    records = {
        "a@x.pk": {"verified": False, "confidence": 79},
        "b@x.pk": {"verified": True, "confidence": 97},
    }
    data = [
        {"company_name": "A", "email": "a@x.pk", "email_verified": True},
        {"company_name": "B", "email": "b@x.pk", "email_verified": False},
    ]
    with patch("tools.results_organizer_tool.get_email_record", side_effect=records.get):
        result = organize_results.invoke({"raw_results": json.dumps(data)})
    assert "a@x.pk (not verified, 79% confidence)" in result
    assert "b@x.pk (verified by Hunter.io, 97% confidence)" in result
    print("PASS: email labels come from Hunter.io's record, not the agent's flag")


if __name__ == "__main__":
    test_email_label_comes_from_hunter_not_the_agent()
    test_full_valid_batch_formats_correctly()
    test_single_object_input_treated_as_one_item_batch()
    test_missing_optional_fields_get_defaults()
    test_entry_missing_company_name_skipped_not_fatal()
    test_invalid_json_reported_clearly()
    test_empty_input_reported_clearly()
    test_non_list_non_dict_json_rejected()
    print("\nAll tests passed.")
