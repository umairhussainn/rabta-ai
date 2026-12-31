"""
Tool 6: Job postings search.

This is a distinct tool from search_pakistani_companies (Tool 1), not
a variant of it — the two solve different problems:
- Tool 1 finds company *websites* via general web search, useful for
  understanding what a company does.
- This tool finds actual *job/internship listings* by searching job
  board domains specifically (Rozee.pk, LinkedIn Jobs, Indeed
  Pakistan, Mustakbil), and biases results toward recent postings.

Honesty about a real limitation: "most recent" here is approximate,
not guaranteed real-time. It depends on (a) Google's search index
freshness for the query, and (b) whether the job board's listing page
exposes a parseable "posted X days ago" phrase in its snippet — not
every listing does. Results with no detectable recency signal are
still returned, just sorted after the ones that have one, and clearly
marked as "posting date unknown" rather than silently guessed.

Honesty about a second real limitation: the "link" field for a listing
is very often the job board's SEARCH RESULTS page (e.g.
pk.indeed.com/q-...-jobs.html), not the individual posting or the
hiring company's own site — that's simply what Google tends to index
and rank for a generic query, and there's no reliable way to force it
to surface a specific posting URL instead. Scraping that link gets
nothing useful about the actual company. To make the results usable
anyway, each listing includes a best-effort company_name extracted
from the snippet text (which does contain real per-listing detail,
even when the link doesn't) — the agent is expected to search for
that company's own site separately (see the system prompt in
app/agent.py) rather than ever scraping the job board link directly.
"""
import re
from urllib.parse import unquote
from langchain.tools import tool
import requests
from config import SERPAPI_KEY, check_keys
from retry_utils import call_with_backoff
from cache import ttl_cache

# Job boards with meaningful Pakistani listings coverage. Restricting
# the search to these domains (via Google's site: operator) is what
# actually returns job postings instead of general company pages.
JOB_BOARD_DOMAINS = [
    "rozee.pk",
    "linkedin.com/jobs",
    "pk.indeed.com",
    "mustakbil.com",
]

# Google's date-range search parameter (SerpAPI passes this through
# as `tbs`). Restricting to a recent window is what makes "most
# recent" mean something, rather than returning whatever Google has
# indexed regardless of age.
RECENCY_WINDOWS = {
    "day": "qdr:d",
    "week": "qdr:w",
    "month": "qdr:m",
}

# Matches phrases like "3 days ago", "1 hour ago", "2 weeks ago" that
# job boards commonly show in their listing snippets. Used as a rough
# recency signal for sorting — not a substitute for a real posted-date
# field, which SerpAPI's organic results don't reliably expose.
RECENCY_PATTERN = re.compile(
    r"(\d+)\s+(hour|hours|day|days|week|weeks|month|months)\s+ago", re.IGNORECASE
)

_HOURS_PER_UNIT = {
    "hour": 1, "hours": 1,
    "day": 24, "days": 24,
    "week": 24 * 7, "weeks": 24 * 7,
    "month": 24 * 30, "months": 24 * 30,
}

# Phrases that indicate a snippet segment is a description sentence,
# not a company name — used to skip past them when looking for the
# name. Company names in these snippets are short and don't contain
# verbs like these.
_DESCRIPTION_MARKERS = (
    "looking for", "seeking", "experience", "responsible", "join our",
    "we are", "you will", "years of", "candidate", "requirements",
)

# Words that mark a segment as job-board UI/filter boilerplate rather
# than a company name. Found via a real false positive in live
# testing: Rozee.pk's snippet included a salary-filter dropdown
# ("Select Salary 5,000 - 5,999 6,000 - 6,999") that otherwise passed
# every other check (short, no description verbs, starts uppercase).
_FILTER_UI_MARKERS = (
    "select ", "salary", "filter", "category:", "location:",
    "showing ", "results for", "sort by",
    # LinkedIn boilerplate that follows the title in snippets:
    "early applicant", "easy apply", "actively hiring", "apply now", "applicants",
)

# Matches a number range like "5,000 - 5,999" — the specific shape of
# the salary-filter boilerplate above. Checked separately from the
# word markers since this pattern is a stronger, more specific signal
# than any single keyword, and catches similar filter UI text (date
# ranges, page ranges) that might not contain "salary" or "select" at
# all. Deliberately NOT rejecting every segment containing any digit —
# real Pakistani companies do sometimes have digits in their name
# (e.g. "10Pearls") — only this specific range-of-numbers shape.
_NUMBER_RANGE_PATTERN = re.compile(r"\d{1,3}(?:,\d{3})*\s*-\s*\d{1,3}(?:,\d{3})*")

MAX_COMPANY_NAME_LENGTH = 50


# Common Pakistani place names, used to recognise a snippet segment
# that is a LOCATION rather than a company name.
_LOCATION_WORDS = (
    "pakistan", "punjab", "sindh", "balochistan", "khyber", "islamabad",
    "islāmābād", "karachi", "karāchi", "lahore", "rawalpindi", "peshawar",
    "quetta", "faisalabad", "multan",
)

# Words that fit the "<X> hiring <Role>" title shape but are filler,
# not a company ("Now hiring: ...", "We are hiring ...").
_NOT_COMPANY_WORDS = {
    "now", "we are", "we're", "actively", "urgently", "immediately",
    "currently", "also", "company", "is", "are", "still", "top",
}


def _looks_like_location_or_date(segment: str) -> bool:
    """
    True for text like "Lahore, Punjab, Pakistan 3 days ago" — a
    location and/or posting-age phrase, not a company name. Found via a
    real false positive: the previous heuristic returned exactly that
    string as a company name for a LinkedIn listing.

    A comma-separated place list is the tell (two or more commas, or one
    comma plus a known place name). A single place word alone is NOT
    rejected, since real companies contain them ("Pakistan State Oil").
    """
    if RECENCY_PATTERN.search(segment):
        return True
    commas = segment.count(",")
    lowered = segment.lower()
    if commas >= 2:
        return True
    return commas >= 1 and any(word in lowered for word in _LOCATION_WORDS)


def _company_from_title(title: str | None) -> str | None:
    """
    LinkedIn titles follow "<Company> hiring <Role> [in <Place>]" — e.g.
    "Hire Feed hiring Robotics Researcher (Remote) in Pakistan" ->
    "Hire Feed". A structured pattern, so far more reliable than
    guessing from snippet prose.
    """
    if not title:
        return None
    match = re.match(r"^(.{2,50}?)\s+hiring\s+\S", title.strip())
    if not match:
        return None
    candidate = match.group(1).strip()
    if candidate.lower() in _NOT_COMPANY_WORDS:
        return None
    return candidate


def _company_from_linkedin_url(link: str | None) -> str | None:
    """
    LinkedIn job URLs end in "<job-title-slug>-at-<company-slug>-<id>",
    e.g. ".../jobs/view/ai-engineer-at-makcomms-4468357260" -> "Makcomms".
    Uses the LAST "-at-" since a job title can itself contain one.
    """
    if not link or "linkedin.com/jobs/view/" not in link:
        return None
    slug = unquote(link.split("/jobs/view/", 1)[1]).split("?")[0].strip("/")
    match = re.match(r"^.*-at-(.+?)-\d{6,}$", slug)
    if not match:
        return None
    return " ".join(word.capitalize() for word in match.group(1).split("-")) or None


def _extract_company_name(snippet: str, title: str | None = None, link: str | None = None) -> str | None:
    """
    Best-effort extraction of a hiring company's name. Structured
    sources are tried first — the LinkedIn title pattern and the
    LinkedIn URL slug, both deterministic — and only then does it fall
    back to guessing from snippet prose, which is heuristic.

    Snippet heuristic: best-effort extraction from a search
    snippet. Job board snippets (Indeed etc.) commonly follow the
    pattern "<Job Title> - <Location>. <Company Name>. <Location>.
    <description...>" — e.g. "Senior Software Engineer (AI/ML) -
    Remote. CloudPSO Inc. Pakistan. We are looking for...". This looks
    for a short, non-description segment shortly after the title
    segment. Returns None when the snippet doesn't follow a
    recognizable pattern — a missed extraction is fine (the agent
    still has the raw snippet to work with), a wrong one would be
    worse, so this stays conservative.
    """
    structured = _company_from_title(title) or _company_from_linkedin_url(link)
    if structured:
        return structured

    if not snippet:
        return None

    segments = [s.strip() for s in snippet.split(". ") if s.strip()]
    if len(segments) < 2:
        return None

    # Segment 0 is almost always the job title, not the company —
    # skip it and look at the next few segments. Widened to 1:4
    # (rather than 1:3) since some job boards (Rozee.pk in particular)
    # front-load a segment of filter UI boilerplate before the real
    # company name appears.
    for segment in segments[1:4]:
        if len(segment) > MAX_COMPANY_NAME_LENGTH:
            continue
        if any(marker in segment.lower() for marker in _DESCRIPTION_MARKERS):
            continue
        if any(marker in segment.lower() for marker in _FILTER_UI_MARKERS):
            continue
        if _NUMBER_RANGE_PATTERN.search(segment):
            continue
        if _looks_like_location_or_date(segment):
            continue
        # Accept a segment starting with an uppercase letter OR a
        # digit — some real Pakistani companies have digit-led names
        # (e.g. "10Pearls"). isupper() alone would wrongly reject
        # these, since it returns False for a digit character, not
        # just for lowercase letters.
        if segment[:1].isupper() or segment[:1].isdigit():
            return segment

    return None


def _build_job_query(query: str) -> str:
    """Restricts the search to known job board domains, appending Pakistan context."""
    site_filter = " OR ".join(f"site:{domain}" for domain in JOB_BOARD_DOMAINS)
    return f"{query} Pakistan jobs ({site_filter})"


def _extract_hours_ago(snippet: str) -> int | None:
    """
    Parses a 'posted X days/hours/weeks ago' phrase from a result
    snippet into an approximate hours-ago number, for sorting most
    recent first. Returns None if no such phrase is found — the
    listing may still be recent, it just isn't reported as text in
    a format this can detect.
    """
    match = RECENCY_PATTERN.search(snippet or "")
    if not match:
        return None
    amount, unit = match.groups()
    return int(amount) * _HOURS_PER_UNIT[unit.lower()]


def _is_non_job_page(link: str | None, title: str | None) -> bool:
    """
    True for pages that are never a job posting — salary-comparison and
    career-advice pages that job boards also rank well. A live run
    returned "Dispatcher salary in Pakistan" for an AI/ML search; such
    pages only waste the agent's reasoning steps (each costs LLM quota).
    """
    if link and ("/salaries" in link or "/career/" in link):
        return True
    return bool(title and re.search(r"\bsalar(?:y|ies)\s+in\b", title, re.IGNORECASE))


@ttl_cache(seconds=600)
def _search_jobs_raw(query: str, num_results: int, recency: str) -> list[dict]:
    """
    Does the actual SerpAPI call with a date-range filter. Separated
    from the @tool-decorated function so it's directly unit-testable.
    """
    missing = check_keys(["SERPAPI_KEY"], values={"SERPAPI_KEY": SERPAPI_KEY})
    if missing:
        raise RuntimeError(
            f"Missing required key(s): {', '.join(missing)}. "
            "Add them to your .env file."
        )

    params = {
        "q": _build_job_query(query),
        "api_key": SERPAPI_KEY,
        "num": num_results,
        "engine": "google",
        "tbs": RECENCY_WINDOWS.get(recency, RECENCY_WINDOWS["week"]),
    }

    def _do_request():
        response = requests.get("https://serpapi.com/search", params=params, timeout=15)
        response.raise_for_status()
        return response

    response = call_with_backoff(_do_request, max_attempts=2)
    data = response.json()

    results = data.get("organic_results", [])
    listings = []
    for r in results:
        snippet = r.get("snippet", "")
        hours_ago = _extract_hours_ago(snippet)
        if _is_non_job_page(r.get("link"), r.get("title")):
            continue
        company_name = _extract_company_name(snippet, title=r.get("title"), link=r.get("link"))
        listings.append({
            "title": r.get("title"),
            "link": r.get("link"),
            "snippet": snippet,
            "hours_ago": hours_ago,
            "company_name": company_name,
        })

    # Most recent first; listings with no detectable recency signal
    # sort last rather than being dropped — a real posting without a
    # parseable date is still a real posting.
    listings.sort(key=lambda x: x["hours_ago"] if x["hours_ago"] is not None else float("inf"))
    return listings


@tool
def search_job_postings(query: str, recency: str = "week") -> str:
    """
    Search job boards for recent Pakistani job/internship postings.
    Input: query string describing the role/industry/city (e.g.
    "software engineering internships in Lahore"), and an optional
    recency window — "day", "week", or "month" (default "week") —
    controlling how far back the search looks.
    Output: a string list of listings sorted most-recent-first, each
    with title, link, snippet, how long ago it was posted (when
    detectable), and a best-effort company_name (may be missing).

    IMPORTANT: the "link" field usually points to the job board's
    SEARCH RESULTS page, not the individual posting or the hiring
    company's own website — do not scrape it directly. Instead, when
    company_name is present, search for that company's own site
    (search_pakistani_companies with "<company_name> official
    website") before scraping or looking up its email. Never raises;
    returns a clear message on missing keys, no results, or a network
    error.
    """
    try:
        listings = _search_jobs_raw(query, num_results=10, recency=recency)
    except RuntimeError as e:
        return str(e)
    except requests.exceptions.RequestException as e:
        return f"Job search failed due to a network/API error: {e}"

    if not listings:
        return "No job postings found for this query. Try a broader query or a wider recency window (e.g. 'month')."

    formatted = []
    for listing in listings:
        if listing["hours_ago"] is not None:
            posted = f"{listing['hours_ago']}h ago" if listing["hours_ago"] < 24 else f"{listing['hours_ago'] // 24}d ago"
        else:
            posted = "posting date unknown"
        # A short sentinel, not a repeated instruction — the actual
        # "don't scrape, search by name instead" guidance already
        # lives once in the system prompt (app/agent.py). Embedding a
        # long imperative sentence as a data field's value risks the
        # model treating instructional text as literal data to copy
        # verbatim into a downstream company_name argument.
        company_name = listing.get("company_name") or "UNKNOWN"
        formatted.append(
            f"{{'title': {listing['title']!r}, 'company_name': {company_name!r}, "
            f"'link (search-results page, do not scrape)': {listing['link']!r}, "
            f"'posted': {posted!r}, 'snippet': {listing['snippet']!r}}}"
        )
    return str(formatted)
