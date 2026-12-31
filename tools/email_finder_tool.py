"""
Tool 3: Email finder.

Given a company domain, this tool tries to find a real contact email
two ways:
1. Hunter.io domain search — returns emails with a confidence score and
   a verification status, when the key is available and the domain is in
   their data. Being listed by Hunter is NOT the same as being verified:
   only a status of "valid" is reported as verified.
2. Common Pakistani business email pattern guessing — info@domain,
   contact@domain, sales@domain, hello@domain, admin@domain,
   hr@domain, careers@domain — as a fallback when Hunter.io has
   nothing or the key isn't set.

Design choice: unlike Tool 1 (search), a missing HUNTER_API_KEY is
NOT a hard failure here — pattern guessing works with zero keys, so
this tool degrades to "guess only" mode instead of refusing to run.
Every guessed (not verified) email is clearly labeled as such, so
the agent — and eventually the user — never mistakes a guess for a
confirmed contact.
"""
from langchain.tools import tool
import requests
from config import HUNTER_API_KEY, check_keys
from retry_utils import call_with_backoff
from cache import ttl_cache

# Common patterns seen on Pakistani business sites. hr/careers are
# included alongside the general business inboxes since this tool is
# also used for job/internship outreach, not just B2B sales — a
# generic info@ address is unlikely to route to the right person for
# a hiring inquiry the way hr@/careers@ would.
COMMON_PATTERNS = ["info", "contact", "hello", "sales", "admin", "hr", "careers"]


# What Hunter.io said about each address seen in this process. The results
# organizer and the drafter read this, so the label shown to the user and
# the greeting come from Hunter's data, not from the LLM's retelling of it.
_known_emails: dict[str, dict] = {}


def get_email_record(email: str) -> dict | None:
    """Hunter.io's record for an address, or None if Hunter never returned it."""
    return _known_emails.get((email or "").strip().lower())


def _guess_emails(domain: str) -> list[str]:
    """Builds candidate emails from common patterns for a given domain."""
    domain = domain.strip().lower().replace("https://", "").replace("http://", "").rstrip("/")
    return [f"{pattern}@{domain}" for pattern in COMMON_PATTERNS]


@ttl_cache(seconds=600)
def _hunter_domain_search(domain: str, timeout: int = 10) -> list[dict]:
    """
    Calls Hunter.io's domain-search endpoint. Returns a list of
    {"email", "confidence", "verified", "first_name"} dicts, best
    address first, or an empty list if Hunter has no data for this
    domain. Addresses Hunter marks as invalid are dropped. Retries automatically on a
    rate-limit response; any other failure still raises up to the
    caller (find_company_email), which treats it as "fall back to
    pattern guessing" rather than a hard failure.
    """
    domain = domain.strip().lower().replace("https://", "").replace("http://", "").rstrip("/")
    params = {"domain": domain, "api_key": HUNTER_API_KEY, "limit": 5}

    def _do_request():
        response = requests.get("https://api.hunter.io/v2/domain-search", params=params, timeout=timeout)
        response.raise_for_status()
        return response

    response = call_with_backoff(_do_request, max_attempts=2)
    data = response.json()

    emails = data.get("data", {}).get("emails", [])
    results = []
    for e in emails:
        status = (e.get("verification") or {}).get("status")
        if not e.get("value") or status == "invalid":
            continue
        results.append({
            "email": e["value"],
            "confidence": e.get("confidence"),
            "verified": status == "valid",
            # A shared inbox (info@) has no person to greet by name.
            "first_name": (e.get("first_name") or "") if e.get("type") != "generic" else "",
        })
    results.sort(key=lambda r: (r["verified"], r["confidence"] or 0), reverse=True)
    return results


@tool
def find_company_email(domain: str) -> str:
    """
    Find a contact email for a company given its domain (e.g.
    "taleemabad.com" or a full URL — either works).
    Output: emails found by Hunter.io, best first, each with its
    confidence score and whether it is verified; otherwise a set of common-pattern guesses clearly
    labeled as unverified. Never raises — a Hunter.io failure just
    means we fall back to guesses instead of stopping the agent.
    """
    if not domain:
        return "No domain provided. Cannot search for emails."

    found = []
    missing = check_keys(["HUNTER_API_KEY"], values={"HUNTER_API_KEY": HUNTER_API_KEY})
    if not missing:
        try:
            found = _hunter_domain_search(domain)
        except requests.exceptions.RequestException:
            # Hunter.io down or quota exceeded — fall through to guesses,
            # don't fail the whole tool over a secondary data source.
            found = []

    guesses = _guess_emails(domain)

    if found:
        for e in found:
            _known_emails[e["email"].strip().lower()] = e
        found_str = ", ".join(
            f"{e['email']} ({'verified' if e['verified'] else 'not verified'}, confidence: {e['confidence']}%)"
            for e in found
        )
        return f"Email(s) found via Hunter.io: {found_str}"

    guess_str = ", ".join(guesses)
    note = "" if not missing else " (HUNTER_API_KEY not set — guesses only, no verification available)"
    return f"No verified emails found. Unverified pattern guesses: {guess_str}{note}"
