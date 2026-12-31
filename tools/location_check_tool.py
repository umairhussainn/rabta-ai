"""
Tool: company location check.

Exists because of a real live run: asked for "EdTech startups in
Lahore", the agent picked companies off a Pakistan-wide listicle and
drafted emails for firms based in other cities — nothing ever checked
where a company actually is.

Design choice — the verdict is computed deterministically in code, not
judged by the LLM: one search for the company plus the city, then a
result only counts as evidence if the SAME title/snippet mentions both
the company and the city. A page that merely mentions the city (e.g.
a "Top startups in Lahore" list that doesn't name this company) never
confirms anything. Reuses the company search's SerpAPI call, so it
gets the same retry, caching and Pakistan-weighting for free.
"""
import re
import requests
from langchain.tools import tool
from tools.search_tool import _search_companies_raw

PAKISTANI_CITIES = [
    "Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Multan",
    "Peshawar", "Quetta", "Sialkot", "Hyderabad", "Gujranwala",
]

# Words too generic to identify a company on their own.
_GENERIC_WORDS = {
    "pvt", "ltd", "private", "limited", "inc", "llc", "co", "company", "the",
    "technologies", "technology", "tech", "solutions", "systems", "group",
    "services", "software", "digital", "labs", "pakistan", "pk",
}


def _name_tokens(company_name: str) -> list[str]:
    """Distinctive words of a company name (e.g. 'Arbisoft (Pvt) Ltd' -> ['arbisoft'])."""
    words = re.findall(r"[a-z0-9]+", company_name.lower())
    tokens = [w for w in words if len(w) >= 3 and w not in _GENERIC_WORDS]
    return tokens or [w for w in words if len(w) >= 3]


def _mentions(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word.lower())}\b", text) is not None


def _assess_location(company_name: str, city: str, results: list[dict]) -> str:
    """Pure verdict logic, separated from the network call so it's directly testable."""
    tokens = _name_tokens(company_name)
    other_cities: dict[str, int] = {}

    for r in results:
        text = f"{r.get('title') or ''} {r.get('snippet') or ''}".lower()
        if not tokens or not any(_mentions(text, t) for t in tokens):
            continue  # this result isn't about the company at all
        if _mentions(text, city):
            evidence = (r.get("snippet") or r.get("title") or "")[:200]
            return f"CONFIRMED: {company_name} is linked to {city}. Evidence: \"{evidence}\" ({r.get('link')})"
        for other in PAKISTANI_CITIES:
            if other.lower() != city.lower() and _mentions(text, other):
                other_cities[other] = other_cities.get(other, 0) + 1

    if other_cities:
        elsewhere = ", ".join(sorted(other_cities, key=other_cities.get, reverse=True))
        return (
            f"NOT CONFIRMED: no result links {company_name} to {city}; results about it "
            f"mention {elsewhere} instead. Treat it as NOT in {city}."
        )
    return f"UNKNOWN: search results don't say where {company_name} is based."


@tool
def verify_company_location(company_name: str, city: str) -> str:
    """
    Check whether a company is actually based in (or has an office in)
    a given city. Use this before drafting for any company when the
    user asked for companies in a specific city.
    Input: company name and the city the user asked for.
    Output: starts with CONFIRMED (with evidence), NOT CONFIRMED (with
    the cities results point to instead), or UNKNOWN. Never raises —
    a failed search returns UNKNOWN with the reason.
    """
    if not company_name or not city:
        return "UNKNOWN: company name and city are both required."
    try:
        results = _search_companies_raw(f'"{company_name}" {city} office headquarters')
    except RuntimeError as e:  # missing key
        return f"UNKNOWN: {e}"
    except requests.exceptions.RequestException as e:
        return f"UNKNOWN: location search failed due to a network/API error: {e}"
    return _assess_location(company_name, city, results)
