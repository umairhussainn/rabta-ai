"""
Tool 2: Website scraper.

Takes a company URL (found by Tool 1) and extracts:
- readable page text (company description, services)
- any email address visible on the page (regex-based)

Design choice: this tool must NEVER raise an exception up to the
agent. Real-world scraping hits dead links, timeouts, bot-blocking,
redirects, and broken HTML constantly — a single bad URL should
never stall or crash the whole agent run. Every failure path returns
a plain string the agent can read and act on.
"""
import re
from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from cache import ttl_cache

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")

# Matches a clean http(s) URL, stopping at the first character that's
# almost certainly not part of a real URL — brackets, braces,
# parens, or quotes. This exists because the agent has been observed
# passing malformed input like markdown-link syntax leaking into the
# URL argument (e.g. "https://site.com['}](https://site.com'}/))"),
# which the old plain startswith("https://") check let straight
# through. Extracting the clean prefix recovers the real URL instead
# of either rejecting a genuinely fine link or sending a garbled
# request that only happens to work by luck.
URL_EXTRACT_PATTERN = re.compile(r"https?://[^\s\[\]{}()'\"<>]+")

# Emails that show up on pages but are useless for outreach (image
# placeholders, WordPress defaults, etc.) — filtered out before we
# report a "found" email.
JUNK_EMAIL_PATTERNS = ("example.com", "yourdomain.com", "sentry.io", "wixpress.com")

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def _clean_url(raw_url: str) -> str | None:
    """
    Extracts a clean URL from potentially-malformed input. Returns
    None if no valid http(s) URL substring is found at all — that's a
    genuinely unusable input, not just a formatting quirk.
    """
    if not raw_url:
        return None
    match = URL_EXTRACT_PATTERN.search(raw_url)
    return match.group(0) if match else None


def _extract_emails(soup: BeautifulSoup, raw_html: str) -> list[str]:
    """
    Finds email addresses two ways: visible mailto: links (most
    reliable) and a regex pass over the raw HTML (catches emails
    written as plain text, not just links). Deduplicates and filters
    junk domains.
    """
    found = set()

    for link in soup.find_all("a", href=True):
        if link["href"].startswith("mailto:"):
            addr = link["href"].replace("mailto:", "").split("?")[0].strip()
            if addr:
                found.add(addr)

    for match in EMAIL_REGEX.findall(raw_html):
        found.add(match)

    clean = [
        e for e in found
        if not any(junk in e.lower() for junk in JUNK_EMAIL_PATTERNS)
    ]
    return sorted(clean)


def _extract_text(soup: BeautifulSoup, max_chars: int = 800) -> str:
    """
    Pulls readable paragraph text for the agent to reason over when
    personalizing the cold email later. Capped at max_chars so we
    don't blow up the agent's context window with a huge page.
    """
    paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
    text = " ".join(p for p in paragraphs if p)
    return text[:max_chars]


@ttl_cache(seconds=600)
def _scrape_raw(url: str, timeout: int = 10) -> dict:
    """
    Does the actual HTTP request + parsing. Separated from the
    @tool-decorated function so it's directly unit-testable without
    going through LangChain's tool-calling machinery.
    """
    response = requests.get(url, timeout=timeout, headers=REQUEST_HEADERS)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    return {
        "text": _extract_text(soup),
        "emails": _extract_emails(soup, response.text),
    }


@tool
def scrape_company_website(url: str) -> str:
    """
    Visit a company website and extract key information.
    Input: company website URL (e.g. from search tool results)
    Output: a short company description and any email address found
    on the page. If the site can't be reached or times out, returns
    a clear "could not access" message instead of raising — so a
    single dead link never stops the agent.
    """
    if not url or not url.strip():
        return "No URL provided. Skipping this site."

    cleaned_url = _clean_url(url)
    if not cleaned_url:
        return f"Invalid URL provided: '{url}'. Skipping this site."
    url = cleaned_url

    try:
        result = _scrape_raw(url)
    except requests.exceptions.Timeout:
        return f"Could not access {url}: request timed out. No data extracted."
    except requests.exceptions.HTTPError as e:
        return f"Could not access {url}: site returned an error ({e}). No data extracted."
    except requests.exceptions.RequestException as e:
        return f"Could not access {url}: {e}. No data extracted."

    if not result["text"] and not result["emails"]:
        return f"Accessed {url} but found no readable content or email. Site may be JS-rendered."

    email_str = ", ".join(result["emails"]) if result["emails"] else "none found on page"
    return f"Company info: {result['text']}... Email(s) found: {email_str}"
