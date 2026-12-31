"""
Tests for verify_company_location.

Runs offline: the verdict logic is tested directly on fake search
results, and the tool itself with the SerpAPI call mocked out.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch
import requests
from tools.location_check_tool import _assess_location, _name_tokens, verify_company_location


def test_confirmed_when_one_result_names_company_and_city():
    results = [{"title": "Arbisoft | LinkedIn", "snippet": "Arbisoft is a software company headquartered in Lahore, Punjab.", "link": "https://linkedin.com/company/arbisoft"}]
    verdict = _assess_location("Arbisoft", "Lahore", results)
    assert verdict.startswith("CONFIRMED")
    assert "linkedin.com/company/arbisoft" in verdict
    print("PASS: a result naming both the company and the city confirms the location")


def test_live_bug_company_in_other_city_is_not_confirmed():
    """
    The exact live failure: asked for Lahore, the agent used a company
    whose results only ever point to Islamabad.
    """
    results = [
        {"title": "Taleemabad", "snippet": "Taleemabad is an EdTech company based in Islamabad, Pakistan.", "link": "https://x"},
        {"title": "Taleemabad - Crunchbase", "snippet": "Taleemabad, Islamabad. K-5 learning.", "link": "https://y"},
    ]
    verdict = _assess_location("Taleemabad", "Lahore", results)
    assert verdict.startswith("NOT CONFIRMED")
    assert "Islamabad" in verdict
    print("PASS: a company whose results point to another city is NOT CONFIRMED")


def test_city_list_page_without_company_does_not_confirm():
    """A 'Top startups in Lahore' page that doesn't name this company is no evidence."""
    results = [{"title": "Top 10 EdTech startups in Lahore", "snippet": "Discover the best EdTech companies in Lahore.", "link": "https://z"}]
    assert _assess_location("Maqsad", "Lahore", results).startswith("UNKNOWN")
    print("PASS: a city-only page that doesn't mention the company confirms nothing")


def test_generic_words_are_not_used_to_match_a_company():
    assert _name_tokens("Liquid Technologies (Pvt) Ltd") == ["liquid"]
    results = [{"title": "Systems Ltd", "snippet": "Systems Ltd, Lahore — technology services.", "link": "https://s"}]
    # "Technologies"/"Ltd" alone must not make a Systems Ltd result count as Liquid Technologies.
    assert _assess_location("Liquid Technologies", "Lahore", results).startswith("UNKNOWN")
    print("PASS: generic words like 'Technologies' or 'Ltd' never match a company on their own")


def test_tool_reports_network_failure_as_unknown():
    with patch("tools.location_check_tool._search_companies_raw", side_effect=requests.exceptions.ConnectionError("down")):
        verdict = verify_company_location.invoke({"company_name": "Arbisoft", "city": "Lahore"})
    assert verdict.startswith("UNKNOWN") and "network" in verdict
    print("PASS: a failed location search returns UNKNOWN instead of raising")


def test_tool_end_to_end_with_mocked_search():
    fake = [{"title": "Maqsad", "snippet": "Maqsad, Karachi-based test prep startup.", "link": "https://m"}]
    with patch("tools.location_check_tool._search_companies_raw", return_value=fake) as mock_search:
        verdict = verify_company_location.invoke({"company_name": "Maqsad", "city": "Lahore"})
    assert verdict.startswith("NOT CONFIRMED") and "Karachi" in verdict
    assert "Lahore" in mock_search.call_args[0][0]
    print("PASS: tool searches for company + city and returns the computed verdict")


if __name__ == "__main__":
    test_confirmed_when_one_result_names_company_and_city()
    test_live_bug_company_in_other_city_is_not_confirmed()
    test_city_list_page_without_company_does_not_confirm()
    test_generic_words_are_not_used_to_match_a_company()
    test_tool_reports_network_failure_as_unknown()
    test_tool_end_to_end_with_mocked_search()
    print("\nAll tests passed.")
