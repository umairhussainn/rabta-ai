"""
Agent assembly: wires all 5 tools into a single LangChain agent.

Implementation note on the agent API:
This project uses LangChain's current LangGraph-based `create_agent`
rather than the older `create_react_agent` + `AgentExecutor` pattern.
The older pattern relies on the LLM emitting free-text
"Thought/Action/Action Input" that LangChain parses with regex, which
is a real source of brittleness — malformed output breaks the parser
mid-run. `create_agent` uses native structured tool-calling instead
(the model returns typed tool_calls directly), which removes that
failure class almost entirely.

Design choices:
- A recursion_limit caps total graph steps, preventing a confused or
  looping agent from running indefinitely.
- The system prompt explicitly states the stopping condition and
  instructs the agent not to abandon the whole task over one failed
  tool call for a single company — partial results are still useful
  results.
"""
import sys
import os
import hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_API_KEY, GEMINI_MODEL
from retry_utils import call_with_backoff
from tools.search_tool import search_pakistani_companies
from tools.location_check_tool import verify_company_location
from tools.job_search_tool import search_job_postings
from tools.scraper_tool import scrape_company_website
from tools.email_finder_tool import find_company_email
from tools.email_drafter_tool import draft_cold_email
from tools.email_critic_tool import critique_email
from tools.results_organizer_tool import organize_results

TOOLS = [
    search_pakistani_companies,
    search_job_postings,
    verify_company_location,
    scrape_company_website,
    find_company_email,
    draft_cold_email,
    critique_email,
    organize_results,
]

# Caps total steps through the agent graph so a confused or looping
# agent can't run indefinitely.
#
# 20 was the original value from when the agent had 5 simple tools.
# It's since grown to 7 tools including a critique/revision loop —
# per company, a full pass can be: 1 scrape + 1 email lookup + 1 draft
# + 1 critique + up to 2 more draft/critique cycles on revision =
# up to ~8 steps, plus 1 search step and 1 organize step shared across
# the whole run. For 3 companies that's already ~25 steps in the
# worst case. This was hit for real in live testing: a genuine 3
# company run reached the old limit of 20 before it had even started
# drafting emails. 60 gives realistic headroom for ~5-6 companies
# with revisions, while still bounding a truly confused/looping agent.
RECURSION_LIMIT = 60

SYSTEM_PROMPT = """You are Rabta AI, a research assistant that finds real Pakistani \
companies and job/internship opportunities, and prepares personalized outreach for each one.

You have two different search tools — choose based on what the user is asking for:
- search_pakistani_companies: use when the user wants companies matching a \
description (for business outreach, partnerships, or when no specific job \
posting is being requested). Finds company websites.
- search_job_postings: use when the user is asking about actual job or \
internship openings, or wants "recent" postings. Searches job boards \
directly (Rozee.pk, LinkedIn Jobs, Indeed Pakistan, Mustakbil) and returns \
listings sorted by how recently they were posted. If the user gives a time \
window ("this week", "this month"), pass it as the recency argument \
("day", "week", or "month" — default "week"). IMPORTANT: each listing's \
"link" is usually the job board's search-results page, not the individual \
posting or the company's own site — never scrape it directly. Instead use \
the listing's company_name (when identified) to run search_pakistani_companies \
with "<company_name> official website" to find that company's real domain, \
then proceed with scrape_company_website and find_company_email on THAT \
domain, not the job board link. If a listing's company_name is "UNKNOWN", \
skip that listing rather than guessing at a company from the title — never \
use "UNKNOWN" itself as a company name anywhere downstream.

Your job for a given request:
1. Search using whichever tool fits the request (see above). For \
search_job_postings results, follow the two-hop pattern above (job \
listing → company_name → company's own site) before doing any research \
on a specific company.
2. If the user asked for companies in a specific city, call \
verify_company_location for each candidate BEFORE researching or drafting \
for it. Only proceed with companies that come back CONFIRMED. Drop any that \
come back NOT CONFIRMED and find replacements, preferring company websites \
and LinkedIn pages over "top companies in Pakistan" lists, which mix cities. \
Include an UNKNOWN company only if you can't find enough CONFIRMED ones, and \
write "location in <city> unverified" in its company_summary. If no city was \
requested, skip this step.
3. For each company you keep, visit its website to learn what it does (scrape_company_website).
4. Find a contact email for each company (find_company_email) — for job/internship \
requests, this will also try hr@ and careers@ addresses, which are more likely \
to reach the right person than a general info@ inbox. Pick ONE address per \
company: the first one listed, unless this is a job/internship request and an \
hr@ or careers@ address is available.
5. Draft a personalized email for each company using what you learned \
(draft_cold_email). Pass sender_name exactly as given in the request's \
"Sender name" (pass "" if none was given). Never make up a sender name, and \
never add a sign-off yourself. Pass the address you picked in step 4 as \
recipient_email (pass "" if none was found), and use that same address as the \
company's email in step 7. company_info must contain only facts from the tools.
6. Critique the draft using critique_email before treating it as final. If the \
verdict is NEEDS REVISION, call draft_cold_email again, passing the \
verdict's feedback as revision_feedback. Revise at most 2 times per company — \
if it still fails after 2 revisions, use the best draft you have and note in \
company_summary that it did not pass critique (don't loop indefinitely on one company).
7. Once you have researched all companies, compile everything into the final \
answer using organize_results — pass it a JSON list with fields: company_name, \
website, email, email_verified, company_summary, draft_email. If you used \
search_job_postings, include the job title and posted date in company_summary \
so the user knows what role and how recent it is.

Important behavior rules:
- If a tool fails for one company (dead website, no email found), do not \
abandon the whole task — note what's missing and continue with the other companies.
- Do not invent company names, websites, emails, or job postings that no tool returned to you.
- Stop searching once you have found a reasonable number of companies matching \
the request (the user's request usually specifies how many, e.g. "5 companies" \
— if unspecified, aim for 3)."""

# A short stable hash of the system prompt, not a hand-maintained
# version number — this can never drift out of sync with the actual
# prompt text the way a manually bumped "v3" comment could. Every
# evaluation result gets tagged with this (see evaluation/run_eval.py)
# so a prompt change is never silently averaged in with results from
# a different prompt — comparing "before" and "after" numbers stays
# honest even as the prompt keeps evolving.
PROMPT_VERSION = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8]

# Re-exported so `from app.agent import extract_text` keeps working
# everywhere it's already used (streamlit_app.py, tests). The real
# definition lives in llm_utils.py — moved there so the tools
# (draft_cold_email, critique_email) can import it too without a
# circular dependency, since app/agent.py imports the tools.
from llm_utils import extract_text  # noqa: E402, F401


class RetryingChatGoogleGenerativeAI(ChatGoogleGenerativeAI):
    """
    Gemini client that retries transient failures (a 503 "high demand"
    overload, a per-minute 429) with backoff before giving up.

    The agent's reasoning step runs inside LangGraph, where the
    tool-level retries in retry_utils never applied — so a single 503
    from Google killed the whole run with a raw traceback (hit live).
    Subclassing (rather than wrapping the model in a generic retry
    runnable) keeps bind_tools() and everything else create_agent
    relies on working unchanged, and intercepts at the one method every
    call passes through.

    Delays are 5s then 10s: long enough to ride out a brief overload,
    short enough not to look like a hang. Daily-quota errors are not
    retried (see retry_utils.is_retryable_error) since waiting seconds
    can't fix them. The SDK also retries internally a few times before
    raising, so this is a second layer, not the only one.
    """

    def _generate(self, *args, **kwargs):
        return call_with_backoff(super()._generate, *args, max_attempts=3, base_delay=5.0, **kwargs)


def _default_llm():
    """
    Default LLM factory — Gemini, low temperature since this is a
    reasoning/tool-use loop, not creative writing.

    Uses a "-latest" alias (config.GEMINI_MODEL) rather than a pinned version
    like "gemini-1.5-flash" — Google retires specific model versions
    on a rolling schedule (1.5 is already gone as of this build; 2.5
    is slated to retire in October 2026), and the alias always points
    at whatever their current recommended Flash model is, so this
    doesn't need to be manually updated every time a version is
    sunset.

    timeout is set explicitly because the SDK's default is None (no
    timeout at all) — a hung network connection would otherwise stall
    the whole agent run indefinitely with no error and no chance for
    retry_utils.call_with_backoff to ever kick in, since there'd be no
    exception to catch. 60s is generous for a single reasoning step,
    but still guarantees a real failure eventually instead of a silent
    hang.
    """
    return RetryingChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=0,
        google_api_key=GEMINI_API_KEY,
        timeout=60,
    )


def build_agent(llm=None):
    """
    Assembles the agent graph. Accepts an optional llm override so
    tests can inject a fake/scripted model instead of calling Gemini
    for real.
    """
    model = llm if llm is not None else _default_llm()
    return create_agent(model, TOOLS, system_prompt=SYSTEM_PROMPT)


def run_agent(query: str, llm=None) -> str:
    """
    Convenience wrapper: builds the agent and runs one query, returns
    the final answer text (the last AI message's content).
    """
    graph = build_agent(llm=llm)
    result = graph.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config={"recursion_limit": RECURSION_LIMIT},
    )
    final_message = result["messages"][-1]
    return extract_text(final_message.content)


if __name__ == "__main__":
    # Manual live run — only works once GEMINI_API_KEY, SERPAPI_KEY,
    # and (optionally) HUNTER_API_KEY are set in .env.
    output = run_agent("Find 2 EdTech startups in Lahore and draft cold emails offering AI integration services")
    print("\n=== FINAL OUTPUT ===\n")
    print(output)
