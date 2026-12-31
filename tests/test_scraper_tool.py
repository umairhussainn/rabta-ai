"""
Tests for Tool 2 (scrape_company_website).

Uses mocked HTTP responses throughout — no real network calls, so
this costs nothing and runs instantly regardless of API keys.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock
import requests
from tools.scraper_tool import scrape_company_website, _extract_emails, _extract_text, _clean_url
from bs4 import BeautifulSoup


def test_invalid_url_rejected_without_network_call():
    """Confirms a malformed URL is rejected before any request is made."""
    result = scrape_company_website.invoke({"url": "not-a-real-url"})
    assert "Invalid URL" in result
    print("PASS: invalid URL rejected without a network call")


def test_mailto_link_extraction():
    """Confirms emails in mailto: links are correctly extracted."""
    html = '<html><body><a href="mailto:contact@taleemabad.com">Email us</a></body></html>'
    soup = BeautifulSoup(html, "html.parser")
    emails = _extract_emails(soup, html)
    assert "contact@taleemabad.com" in emails
    print("PASS: mailto: link email extracted")


def test_plaintext_email_extraction():
    """Confirms emails written as plain visible text (not links) are caught by the regex pass."""
    html = "<html><body><p>Reach us at hello@maqsad.io for inquiries</p></body></html>"
    soup = BeautifulSoup(html, "html.parser")
    emails = _extract_emails(soup, html)
    assert "hello@maqsad.io" in emails
    print("PASS: plain-text email extracted via regex")


def test_junk_emails_filtered_out():
    """Confirms placeholder/junk emails (example.com etc.) never get reported as real contacts."""
    html = '<html><body><a href="mailto:test@example.com">x</a><p>real@company.pk</p></body></html>'
    soup = BeautifulSoup(html, "html.parser")
    emails = _extract_emails(soup, html)
    assert "test@example.com" not in emails
    assert "real@company.pk" in emails
    print("PASS: junk placeholder emails filtered, real ones kept")


def test_successful_scrape_end_to_end():
    """Confirms a full successful scrape returns both text and email in the expected format."""
    mock_html = (
        "<html><body>"
        "<p>Taleemabad is an EdTech platform serving students across Pakistan.</p>"
        '<a href="mailto:info@taleemabad.com">Contact</a>'
        "</body></html>"
    )
    mock_response = MagicMock()
    mock_response.text = mock_html
    mock_response.raise_for_status = MagicMock()

    with patch("tools.scraper_tool.requests.get", return_value=mock_response):
        result = scrape_company_website.invoke({"url": "https://taleemabad.com"})
        assert "EdTech platform" in result
        assert "info@taleemabad.com" in result
    print("PASS: successful scrape returns text + email in expected format")


def test_timeout_handled_gracefully():
    """Confirms a slow/dead site returns a clear message instead of crashing the tool."""
    with patch("tools.scraper_tool.requests.get", side_effect=requests.exceptions.Timeout("timed out")):
        result = scrape_company_website.invoke({"url": "https://slow-site.pk"})
        assert "timed out" in result
        assert "Could not access" in result
    print("PASS: timeout handled gracefully")


def test_http_error_handled_gracefully():
    """Confirms a 404/500 response returns a clear message instead of raising."""
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("404 Not Found")

    with patch("tools.scraper_tool.requests.get", return_value=mock_response):
        result = scrape_company_website.invoke({"url": "https://dead-company.pk"})
        assert "Could not access" in result
    print("PASS: HTTP error handled gracefully")


def test_empty_page_reported_clearly():
    """Confirms a page with no extractable text/email (e.g. JS-rendered site) is flagged, not silently empty."""
    mock_response = MagicMock()
    mock_response.text = "<html><body><div id='root'></div></body></html>"
    mock_response.raise_for_status = MagicMock()

    with patch("tools.scraper_tool.requests.get", return_value=mock_response):
        result = scrape_company_website.invoke({"url": "https://js-heavy-site.pk"})
        assert "no readable content" in result
    print("PASS: empty/JS-rendered page reported clearly")


def test_caching_avoids_a_second_identical_scrape():
    """Confirms _scrape_raw is cached — visiting the same URL twice should only hit the network once."""
    mock_response = MagicMock()
    mock_response.text = "<html><body><p>Unique caching test company</p></body></html>"
    mock_response.raise_for_status = MagicMock()

    with patch("tools.scraper_tool.requests.get", return_value=mock_response) as mock_get:
        # A URL unique to this test only, to avoid any collision with
        # other tests' cached results in this file.
        scrape_company_website.invoke({"url": "https://unique-caching-proof-site.pk"})
        scrape_company_website.invoke({"url": "https://unique-caching-proof-site.pk"})
        assert mock_get.call_count == 1
    print("PASS: an identical repeat scrape is served from cache, not a second network call")


def test_clean_url_recovers_the_exact_malformation_hit_in_live_testing():
    """
    Confirms the exact malformed input observed in a real run —
    markdown-link syntax leaking into the URL argument — is recovered
    into the clean URL, instead of being sent to requests.get garbled
    or silently rejected as invalid.
    """
    malformed = "https://systemsltd.com['}](https://systemsltd.com'}/))"
    assert _clean_url(malformed) == "https://systemsltd.com"
    print("PASS: the exact malformed URL from live testing is recovered correctly")


def test_clean_url_passes_through_a_normal_url_unchanged():
    """Confirms a genuinely clean URL is returned exactly as-is, no unintended alteration."""
    assert _clean_url("https://taleemabad.com") == "https://taleemabad.com"
    assert _clean_url("https://taleemabad.com/about-us") == "https://taleemabad.com/about-us"
    print("PASS: a normal, already-clean URL passes through unchanged")


def test_clean_url_returns_none_for_genuinely_invalid_input():
    """Confirms input with no valid URL substring at all is correctly rejected, not silently misparsed into garbage."""
    assert _clean_url("not a url at all") is None
    assert _clean_url("") is None
    assert _clean_url(None) is None
    print("PASS: genuinely invalid input with no URL substring returns None")


def test_scrape_company_website_recovers_from_malformed_url_input():
    """
    End-to-end confirmation: calling the actual tool with the exact
    malformed input from live testing successfully scrapes the
    recovered clean URL, rather than failing or requesting garbage.
    """
    mock_response = MagicMock()
    mock_response.text = "<html><body><p>Systems Limited company page</p></body></html>"
    mock_response.raise_for_status = MagicMock()

    with patch("tools.scraper_tool.requests.get", return_value=mock_response) as mock_get:
        result = scrape_company_website.invoke({"url": "https://systemsltd.com['}](https://systemsltd.com'}/))"})
        # The actual network call must have used the CLEANED url, not the raw malformed one.
        called_url = mock_get.call_args.args[0]
        assert called_url == "https://systemsltd.com"
    assert "Systems Limited" in result
    print("PASS: the tool recovers from the exact malformed input and scrapes the cleaned URL")


def test_empty_url_reported_clearly():
    """Confirms an empty URL is reported clearly and distinctly from a malformed-but-nonempty one."""
    result = scrape_company_website.invoke({"url": ""})
    assert "No URL provided" in result
    print("PASS: empty URL reported clearly")


if __name__ == "__main__":
    test_invalid_url_rejected_without_network_call()
    test_mailto_link_extraction()
    test_plaintext_email_extraction()
    test_junk_emails_filtered_out()
    test_successful_scrape_end_to_end()
    test_timeout_handled_gracefully()
    test_http_error_handled_gracefully()
    test_empty_page_reported_clearly()
    test_caching_avoids_a_second_identical_scrape()
    test_clean_url_recovers_the_exact_malformation_hit_in_live_testing()
    test_clean_url_passes_through_a_normal_url_unchanged()
    test_clean_url_returns_none_for_genuinely_invalid_input()
    test_scrape_company_website_recovers_from_malformed_url_input()
    test_empty_url_reported_clearly()
    print("\nAll tests passed.")
