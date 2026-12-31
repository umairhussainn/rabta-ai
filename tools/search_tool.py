"""
Tool 1: Pakistan-aware company search.

This is the entry point of the whole agent — every other tool depends
on getting good company candidates out of this one. The key design
choice: we don't just pass the user's raw query to SerpAPI. We augment
it with Pakistan-specific context (.pk domains, LinkedIn Pakistan,
local directories) because a generic search for "EdTech startups
Lahore" tends to surface global/US results, not local ones.
"""
from langchain.tools import tool
import requests
from config import SERPAPI_KEY, check_keys
from retry_utils import call_with_backoff
from cache import ttl_cache


def _build_pakistan_query(query: str) -> str:
    """
    Augments a raw query with Pakistan-specific search context.
    This is a key differentiator versus generic company search —
    an unmodified query tends to surface global/US results instead
    of the local Pakistani companies the request actually needs.
    """
    return f'{query} Pakistan (site:*.pk OR site:linkedin.com/company OR "Pakistan")'


@ttl_cache(seconds=600)
def _search_companies_raw(query: str, num_results: int = 10) -> list[dict]:
    """
    Does the actual SerpAPI call. Separated from the @tool-decorated
    function so it can be unit-tested directly without going through
    the LangChain tool-calling machinery.
    """
    missing = check_keys(["SERPAPI_KEY"], values={"SERPAPI_KEY": SERPAPI_KEY})
    if missing:
        raise RuntimeError(
            f"Missing required key(s): {', '.join(missing)}. "
            "Add them to your .env file."
        )

    augmented_query = _build_pakistan_query(query)
    params = {
        "q": augmented_query,
        "api_key": SERPAPI_KEY,
        "num": num_results,
        "engine": "google",
    }

    def _do_request():
        response = requests.get("https://serpapi.com/search", params=params, timeout=15)
        response.raise_for_status()
        return response

    response = call_with_backoff(_do_request, max_attempts=2)
    data = response.json()

    results = data.get("organic_results", [])
    companies = []
    for r in results:
        companies.append({
            "title": r.get("title"),
            "link": r.get("link"),
            "snippet": r.get("snippet"),
        })
    return companies


@tool
def search_pakistani_companies(query: str) -> str:
    """
    Search for Pakistani companies matching a description.
    Input: search query string, e.g. "EdTech startups in Lahore"
    Output: a string list of company names, links, and snippets found.
    If the search fails or returns nothing, returns a clear message
    saying so rather than raising — so the agent can adapt instead of
    crashing.
    """
    try:
        companies = _search_companies_raw(query)
    except RuntimeError as e:
        return str(e)
    except requests.exceptions.RequestException as e:
        return f"Search failed due to a network/API error: {e}"

    if not companies:
        return "No companies found for this query. Try a broader or differently-worded query."

    return str(companies)
