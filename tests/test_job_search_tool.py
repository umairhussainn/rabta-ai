"""
Tests for Tool 6 (search_job_postings).

All HTTP calls are mocked — no real SerpAPI quota used. The recency
parsing/sorting logic is tested directly since it's the core value of
this tool over a generic company search.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock
import requests
from tools.job_search_tool import (
    search_job_postings,
    _build_job_query,
    _extract_hours_ago,
    _extract_company_name,
    _company_from_title,
    _company_from_linkedin_url,
    _looks_like_location_or_date,
    _is_non_job_page,
    _search_jobs_raw,
)


def test_query_targets_job_board_domains():
    """Confirms the query is restricted to known job board domains, not general web search."""
    q = _build_job_query("software engineering internships in Lahore")
    assert "rozee.pk" in q
    assert "linkedin.com/jobs" in q
    assert "pk.indeed.com" in q
    assert "mustakbil.com" in q
    print("PASS: query restricted to job board domains")


def test_extract_hours_ago_parses_common_phrases():
    """Confirms 'X ago' phrases in snippets are parsed into a consistent hours-ago number."""
    assert _extract_hours_ago("Posted 3 hours ago") == 3
    assert _extract_hours_ago("Posted 2 days ago") == 48
    assert _extract_hours_ago("Posted 1 week ago") == 168
    assert _extract_hours_ago("No recency info here") is None
    assert _extract_hours_ago("") is None
    print("PASS: recency phrases parsed into consistent hours-ago values")


def test_missing_key_raises_clear_error():
    """Confirms a missing SERPAPI_KEY fails with a clear, actionable message."""
    with patch("tools.job_search_tool.SERPAPI_KEY", None):
        result = search_job_postings.invoke({"query": "marketing internships in Karachi"})
        assert "Missing required key" in result
        assert "SERPAPI_KEY" in result
    print("PASS: missing key produces a clear, actionable message")


def test_results_sorted_most_recent_first():
    """
    Confirms listings are sorted by recency, not by whatever order
    the search API returned them in — this is the core value of the
    tool over a generic search.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "organic_results": [
            {"title": "Old Listing", "link": "https://rozee.pk/old", "snippet": "Posted 2 weeks ago"},
            {"title": "Newest Listing", "link": "https://rozee.pk/new", "snippet": "Posted 1 hour ago"},
            {"title": "Middle Listing", "link": "https://rozee.pk/mid", "snippet": "Posted 1 day ago"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", return_value=mock_response):
            listings = _search_jobs_raw("internships", num_results=10, recency="week")
            titles_in_order = [l["title"] for l in listings]
            assert titles_in_order == ["Newest Listing", "Middle Listing", "Old Listing"]
    print("PASS: listings sorted most-recent-first, not API return order")


def test_listings_without_recency_signal_sort_last_not_dropped():
    """Confirms a listing with no detectable date phrase is still included, just sorted after dated ones."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "organic_results": [
            {"title": "No Date Info", "link": "https://rozee.pk/nodate", "snippet": "Great opportunity, apply now"},
            {"title": "Has Date", "link": "https://rozee.pk/dated", "snippet": "Posted 3 hours ago"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", return_value=mock_response):
            listings = _search_jobs_raw("internships without recency phrase", num_results=10, recency="week")
            assert len(listings) == 2
            assert listings[0]["title"] == "Has Date"
            assert listings[1]["title"] == "No Date Info"
    print("PASS: listing with no recency signal kept, sorted after dated listings")


def test_no_results_handled_clearly():
    """Confirms zero results returns a helpful message suggesting a broader search."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"organic_results": []}
    mock_response.raise_for_status = MagicMock()

    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", return_value=mock_response):
            result = search_job_postings.invoke({"query": "extremely obscure niche role xyz"})
            assert "No job postings found" in result
    print("PASS: no results handled with a helpful message")


def test_network_failure_handled_gracefully():
    """Confirms a network/API failure doesn't crash the tool."""
    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", side_effect=requests.exceptions.Timeout("timed out")):
            result = search_job_postings.invoke({"query": "internships in Islamabad"})
            assert "Job search failed" in result
    print("PASS: network failure handled gracefully")


def test_recency_window_maps_to_correct_tbs_param():
    """Confirms the recency argument actually changes the search date-range filter sent to the API."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"organic_results": []}
    mock_response.raise_for_status = MagicMock()

    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", return_value=mock_response) as mock_get:
            _search_jobs_raw("internships", num_results=10, recency="month")
            called_params = mock_get.call_args.kwargs["params"]
            assert called_params["tbs"] == "qdr:m"
    print("PASS: recency window correctly maps to SerpAPI's date-range parameter")


def test_caching_avoids_a_second_identical_api_call():
    """
    Confirms _search_jobs_raw is actually cached — calling it twice
    with identical args should only hit requests.get once. (This is
    also why every other test in this file uses a distinct query
    string: a shared cache means identical args across tests would
    silently return a previous test's mocked result instead of this
    test's own.)
    """
    from cache import ttl_cache  # noqa: F401 (imported for clarity in the assertion below, not used directly)
    mock_response = MagicMock()
    mock_response.json.return_value = {"organic_results": []}
    mock_response.raise_for_status = MagicMock()

    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", return_value=mock_response) as mock_get:
            _search_jobs_raw("unique caching test query", num_results=10, recency="week")
            _search_jobs_raw("unique caching test query", num_results=10, recency="week")
            assert mock_get.call_count == 1
    print("PASS: an identical repeat call is served from cache, not a second API call")


def test_extract_company_name_from_real_indeed_snippet_1():
    """
    Confirms extraction works on the exact snippet text hit in live
    testing — this is the specific real-world failure that motivated
    building this function, so it's tested against the actual data,
    not just a synthetic example.
    """
    snippet = (
        "Senior Software Engineer (AI/ML) - Remote. CloudPSO Inc. Pakistan. "
        "We are looking for a Senior Software Engineer (AI/ML) who ca..."
    )
    assert _extract_company_name(snippet) == "CloudPSO Inc"
    print("PASS: company name correctly extracted from the real CloudPSO snippet")


def test_extract_company_name_from_real_indeed_snippet_2():
    """Confirms extraction works on a second real snippet from the same live trace, with a different company/location structure."""
    snippet = (
        "Principal Software & AI Engineer - Pakistan. Volga Partners. Islamabad. "
        "Strong experience working with international teams and ..."
    )
    assert _extract_company_name(snippet) == "Volga Partners"
    print("PASS: company name correctly extracted from the real Volga Partners snippet")


def test_extract_company_name_returns_none_for_unparseable_snippet():
    """
    Confirms a snippet that doesn't follow the recognizable pattern
    (e.g. an aggregator category-listing snippet with no clean
    per-company structure) returns None rather than guessing wrong —
    a missed extraction is fine, a confidently wrong one is worse.
    """
    snippet = "63 Software intern jobs in Lahore · machine learning engineer jobs in PakistanDigixvalley jobs in Pakistan"
    assert _extract_company_name(snippet) is None
    print("PASS: an unparseable snippet correctly returns None instead of a wrong guess")


def test_extract_company_name_rejects_rozee_salary_filter_boilerplate():
    """
    Regression test for a real false positive hit in live testing:
    Rozee.pk's snippet included salary-filter dropdown boilerplate
    ("Select Salary 5,000 - 5,999 6,000 - 6,999") that the earlier
    version of this function wrongly returned as a company name — it
    was short, had no description verbs, and started with a capital
    letter, so it passed every check that existed at the time.
    """
    snippet = (
        "Junior Data Scientist jobs in Pakistan. Select Salary 5,000 - 5,999 "
        "6,000 - 6,999. AI & Machine Learning Engineer needed for a growing startup."
    )
    result = _extract_company_name(snippet)
    assert result != "Select Salary 5,000 - 5,999 6,000 - 6,999"
    print("PASS: Rozee.pk's salary-filter boilerplate is no longer mistaken for a company name")


def test_extract_company_name_still_accepts_digits_in_real_company_names():
    """
    Confirms the fix for the salary-filter false positive didn't
    overcorrect into rejecting every segment with a digit — several
    real Pakistani tech companies have digits in their name (e.g.
    10Pearls), and those should still extract correctly.
    """
    snippet = "Software Engineer - Lahore. 10Pearls. Lahore. We are looking for a talented engineer."
    assert _extract_company_name(snippet) == "10Pearls"
    print("PASS: a legitimate digit-containing company name still extracts correctly")


def test_extract_company_name_handles_empty_snippet():
    """Confirms empty input doesn't raise, just returns None."""
    assert _extract_company_name("") is None
    assert _extract_company_name(None) is None
    print("PASS: empty/None snippet handled without raising")


def test_search_job_postings_includes_company_name_in_output():
    """
    End-to-end confirmation: the actual tool output includes the
    extracted company_name field and explicitly warns against
    scraping the listing link, per the real problem this was built
    to solve.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "organic_results": [
            {
                "title": "AI ML jobs in Pakistan",
                "link": "https://pk.indeed.com/q-artificial-intelligence-remote-jobs.html",
                "snippet": "Senior Software Engineer (AI/ML) - Remote. CloudPSO Inc. Pakistan. We are looking for a Senior Software Engineer.",
            },
        ]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", return_value=mock_response):
            result = search_job_postings.invoke({"query": "unique output format test query", "recency": "week"})
    assert "CloudPSO Inc" in result
    assert "do not scrape" in result.lower()
    print("PASS: tool output includes extracted company_name and warns against scraping the listing link")


def test_unidentified_company_uses_short_sentinel_not_instructional_text():
    """
    Regression test found via code review (not a live crash): when a
    listing's company name can't be extracted, the tool used to embed
    a long imperative sentence ("not identified — do not scrape the
    link, search for the company by name...") directly as the
    company_name field's value. Embedding instructions inside a data
    field risks an LLM treating that instructional text as literal
    data — e.g. copying the whole sentence into a downstream
    company_name argument. Fixed to use a short, unambiguous "UNKNOWN"
    sentinel instead; the actual instruction lives once in the system
    prompt (app/agent.py), not repeated per listing.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "organic_results": [
            {
                "title": "Generic aggregator listing page",
                "link": "https://pk.indeed.com/q-generic-jobs.html",
                "snippet": "63 jobs available · various listings · no clear per-company structure here",
            },
        ]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", return_value=mock_response):
            result = search_job_postings.invoke({"query": "unique sentinel test query", "recency": "week"})
    assert "'UNKNOWN'" in result
    assert "not identified" not in result.lower()
    print("PASS: unidentified company name uses a short sentinel, not a long instructional sentence embedded as data")


def test_location_and_date_text_is_not_mistaken_for_a_company_name():
    """Regression test for a real false positive: 'Lahore, Punjab, Pakistan 3 days ago' was returned as a company."""
    assert _looks_like_location_or_date("Lahore, Punjab, Pakistan 3 days ago") is True
    assert _looks_like_location_or_date("Islamabad, Islāmābād, Pakistan") is True
    assert _looks_like_location_or_date("Karachi, Pakistan") is True
    assert _looks_like_location_or_date("Pakistan State Oil") is False
    assert _looks_like_location_or_date("CloudPSO Inc") is False
    snippet = "AI Solutions Architect. Lahore, Punjab, Pakistan 3 days ago. Be an early applicant"
    assert _extract_company_name(snippet) is None
    print("PASS: 'Lahore, Punjab, Pakistan 3 days ago' is no longer returned as a company name")


def test_company_extracted_from_linkedin_title_pattern():
    """Real title from live testing: 'Hire Feed hiring Robotics Researcher (Remote) in Pakistan'."""
    assert _company_from_title("Hire Feed hiring Robotics Researcher (Remote) in Pakistan") == "Hire Feed"
    assert _company_from_title("Now hiring: Data Scientist") is None
    assert _company_from_title("We are hiring a Data Scientist") is None
    assert _company_from_title("Machine Learning jobs in Lahore") is None
    print("PASS: company extracted from the LinkedIn 'X hiring Y' title pattern, filler rejected")


def test_company_extracted_from_linkedin_url_slug():
    """Real URLs from live testing carry the company after '-at-'."""
    assert _company_from_linkedin_url(
        "https://pk.linkedin.com/jobs/view/ai-engineer-%E2%80%93-generative-ai-ai-infrastructure-at-makcomms-4468357260"
    ) == "Makcomms"
    assert _company_from_linkedin_url(
        "https://pk.linkedin.com/jobs/view/robotics-researcher-remote-at-hire-feed-4462742615"
    ) == "Hire Feed"
    assert _company_from_linkedin_url(
        "https://pk.linkedin.com/jobs/view/software-engineer-at-scale-at-acme-corp-4468000000"
    ) == "Acme Corp"
    assert _company_from_linkedin_url("https://pk.indeed.com/q-ai-jobs.html") is None
    print("PASS: company extracted from the LinkedIn URL slug, including a title containing '-at-'")


def test_structured_sources_beat_the_snippet_guess():
    """The earlier trace returned 'AI/ML Engineer' for a Hire Feed listing; the title/URL now win."""
    name = _extract_company_name(
        "Islamabad, Islāmābād, Pakistan. AI/ML Engineer. Be an early applicant",
        title="Hire Feed hiring Robotics Researcher (Remote) in Pakistan",
        link="https://pk.linkedin.com/jobs/view/robotics-researcher-remote-at-hire-feed-4462742615",
    )
    assert name == "Hire Feed"
    print("PASS: structured title/URL data takes priority over the unreliable snippet guess")


def test_salary_and_career_pages_are_not_treated_as_job_postings():
    """A live AI/ML search returned 'Dispatcher salary in Pakistan' — never a job posting."""
    assert _is_non_job_page("https://pk.indeed.com/career/dispatcher/salaries", "Dispatcher salary in Pakistan") is True
    assert _is_non_job_page("https://pk.indeed.com/q-x-jobs.html", "Dispatcher salary in Pakistan") is True
    assert _is_non_job_page("https://pk.linkedin.com/jobs/view/ml-engineer-at-acme-4468000000", "Salary Analyst") is False
    mock_response = MagicMock()
    mock_response.json.return_value = {"organic_results": [
        {"title": "Dispatcher salary in Pakistan", "link": "https://pk.indeed.com/career/dispatcher/salaries", "snippet": "Average salary Rs 55219"},
        {"title": "Acme hiring ML Engineer in Lahore", "link": "https://pk.linkedin.com/jobs/view/ml-engineer-at-acme-4468000000", "snippet": "Lahore 2 days ago"},
    ]}
    mock_response.raise_for_status = MagicMock()
    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.job_search_tool.requests.get", return_value=mock_response):
            listings = _search_jobs_raw("unique non job page filter query", num_results=10, recency="week")
    assert len(listings) == 1
    assert listings[0]["company_name"] == "Acme"
    print("PASS: salary pages are filtered out and the real listing keeps its extracted company")


if __name__ == "__main__":
    test_query_targets_job_board_domains()
    test_extract_hours_ago_parses_common_phrases()
    test_missing_key_raises_clear_error()
    test_results_sorted_most_recent_first()
    test_listings_without_recency_signal_sort_last_not_dropped()
    test_no_results_handled_clearly()
    test_network_failure_handled_gracefully()
    test_recency_window_maps_to_correct_tbs_param()
    test_caching_avoids_a_second_identical_api_call()
    test_extract_company_name_from_real_indeed_snippet_1()
    test_extract_company_name_from_real_indeed_snippet_2()
    test_extract_company_name_returns_none_for_unparseable_snippet()
    test_extract_company_name_rejects_rozee_salary_filter_boilerplate()
    test_extract_company_name_still_accepts_digits_in_real_company_names()
    test_extract_company_name_handles_empty_snippet()
    test_search_job_postings_includes_company_name_in_output()
    test_unidentified_company_uses_short_sentinel_not_instructional_text()
    test_location_and_date_text_is_not_mistaken_for_a_company_name()
    test_company_extracted_from_linkedin_title_pattern()
    test_company_extracted_from_linkedin_url_slug()
    test_structured_sources_beat_the_snippet_guess()
    test_salary_and_career_pages_are_not_treated_as_job_postings()
    print("\nAll tests passed.")
