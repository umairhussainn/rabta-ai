"""
Tool 7: Email critique (self-critique quality gate).

Instead of trusting draft_cold_email's first output, this tool checks
a draft against explicit rules before it's finalized — the agent is
expected to call this after drafting, and revise if it fails (see the
system prompt in app/agent.py for the revision loop).

Design choice — deliberately ONE LLM call, not four: word count is
checked deterministically (str.split(), no LLM needed for that — an
LLM call to count words would be slower, costlier, and less reliable
than just counting them). Only the genuinely subjective checks
(does it reference something specific, is there one clear
call-to-action, does it read as generic/templated, does it claim
anything the research doesn't support) go through a
single combined LLM call. This halves the API cost versus judging
each criterion separately, which matters given free-tier quota limits
this project has already run into live.

If the critique call itself fails (bad JSON, API error), this returns
a "passes" result rather than blocking indefinitely — a failed
critique should never be the reason a real draft never reaches the
user. The failure is still reported, just not treated as a hard stop.
"""
import json
import re
from langchain.tools import tool
from config import GEMINI_API_KEY, check_keys
from retry_utils import call_with_backoff
from llm_utils import extract_text
from tools.email_drafter_tool import _get_llm, MAX_WORDS

CRITIQUE_PROMPT_TEMPLATE = """Review this cold outreach email draft for quality.

Company: {company_name}
What we know about them: {company_info}

Draft email:
---
{draft_email}
---

Answer these four questions honestly:
1. Does the email reference something SPECIFIC about {company_name}'s \
actual business (not just their name)?
2. Does it have exactly ONE clear call to action (not zero, not several)?
3. Does it read as generic/templated — could it be sent to almost any company \
with the name swapped?
4. Does it state anything as fact about {company_name}, or about the sender's \
history with them, that is NOT supported by "What we know about them" above? \
Examples: growth, funding, awards, customer numbers, "I've been following your \
work". Don't list descriptions of the sender's own service, or problems worded \
as a possibility ("may", "could").

Respond with ONLY a JSON object, no other text, no markdown code fences:
{{"mentions_specifics": true or false, "single_clear_cta": true or false, \
"sounds_generic": true or false, "unsupported_claims": ["exact phrase from the \
email", ...] or [], "feedback": "one sentence explaining any failing check"}}"""


# Familiarity nobody told us about. Checked in code as well as by the LLM,
# because a live run passed critique with "I've been following how you...".
_FALSE_FAMILIARITY_RE = re.compile(
    r"\b(?:(?:i|we)(?:['’]ve| have)(?: \w+)? (?:been following|followed|admired)"
    r"|(?:big|huge|long-?time) (?:fan|admirer) of)\b",
    re.IGNORECASE,
)


def _check_word_count(draft_email: str, max_words: int = MAX_WORDS) -> bool:
    """Deterministic check — no LLM call needed to count words."""
    return len(draft_email.split()) <= max_words


def _parse_critique_response(raw_text: str) -> dict:
    """
    Parses the LLM's JSON response, stripping markdown code fences if
    present (models frequently wrap JSON in ```json ... ``` even when
    told not to). Raises ValueError on unparseable content, which the
    caller treats as a soft failure, not a crash.
    """
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.MULTILINE).strip()
    data = json.loads(cleaned)
    required = {"mentions_specifics", "single_clear_cta", "sounds_generic", "unsupported_claims", "feedback"}
    if not required.issubset(data.keys()):
        raise ValueError(f"Critique response missing expected fields: {required - data.keys()}")
    if not isinstance(data["unsupported_claims"], list):
        raise ValueError("unsupported_claims must be a list")
    return data


def _critique_raw(draft_email: str, company_name: str, company_info: str) -> dict:
    """
    Does the actual LLM call plus the deterministic word-count check,
    and combines them into one verdict. Separated from the
    @tool-decorated function so it's directly testable.
    """
    llm = _get_llm(temperature=0)  # deterministic-as-possible for a judging task, not creative writing
    prompt = CRITIQUE_PROMPT_TEMPLATE.format(
        company_name=company_name, company_info=company_info, draft_email=draft_email
    )
    response = call_with_backoff(llm.invoke, prompt)
    # Same fix as tools/email_drafter_tool.py's _draft_raw: Gemini
    # sometimes returns content as a list of blocks instead of a
    # plain string, which would otherwise crash _parse_critique_response's
    # raw_text.strip() call. Fixed proactively here after the same
    # bug was confirmed live in the drafter tool.
    subjective = _parse_critique_response(extract_text(response.content))

    word_count_ok = _check_word_count(draft_email)
    unsupported = [str(c) for c in subjective["unsupported_claims"] if c]
    familiarity = _FALSE_FAMILIARITY_RE.search(draft_email)
    if familiarity and not any(familiarity.group(0).lower() in c.lower() for c in unsupported):
        unsupported.append(familiarity.group(0))
    passes = (
        subjective["mentions_specifics"]
        and subjective["single_clear_cta"]
        and not subjective["sounds_generic"]
        and word_count_ok
        and not unsupported
    )

    feedback_parts = []
    if not subjective["mentions_specifics"]:
        feedback_parts.append("doesn't reference anything specific about the company")
    if not subjective["single_clear_cta"]:
        feedback_parts.append("missing a single clear call to action")
    if subjective["sounds_generic"]:
        feedback_parts.append("reads as generic/templated")
    if not word_count_ok:
        feedback_parts.append(f"exceeds {MAX_WORDS} words")
    if unsupported:
        quoted = ", ".join(f'"{c}"' for c in unsupported)
        feedback_parts.append(f"remove claims the research doesn't support: {quoted}")

    return {
        "passes": passes,
        "checks": {
            "mentions_specifics": subjective["mentions_specifics"],
            "single_clear_cta": subjective["single_clear_cta"],
            "not_generic": not subjective["sounds_generic"],
            "under_word_limit": word_count_ok,
            "claims_supported": not unsupported,
        },
        "feedback": "; ".join(feedback_parts) if feedback_parts else "passes all checks",
    }


@tool
def critique_email(draft_email: str, company_name: str, company_info: str) -> str:
    """
    Reviews a drafted cold email against quality rules before it's
    finalized: does it reference something specific about the
    company, does it have exactly one clear call to action, does it
    avoid sounding generic/templated, is every claim supported by the
    research, and is it under the word limit.
    Input: the draft email text, the company name, and what's known
    about the company (same inputs draft_cold_email used).
    Output: a verdict — "PASSES" or "NEEDS REVISION" with specific
    feedback on what to fix. If the critique itself fails (API error,
    unparseable response), returns PASSES with a note — a broken
    critique should never block a real draft from reaching the user.
    """
    missing = check_keys(["GEMINI_API_KEY"], values={"GEMINI_API_KEY": GEMINI_API_KEY})
    if missing:
        return f"Missing required key(s): {', '.join(missing)}. Skipping critique — treating draft as PASSES."

    if not draft_email or not draft_email.strip():
        return "NEEDS REVISION: no draft email provided to critique."

    try:
        result = _critique_raw(draft_email, company_name, company_info)
    except Exception as e:
        # Deliberately broad: a malformed LLM response, a network
        # error, or anything else that goes wrong here should never
        # block a real draft from reaching the user — see module
        # docstring. The specific error is still surfaced in the
        # message for debugging, just not treated as a hard failure.
        return f"PASSES (critique call failed, treating as pass rather than blocking: {e})"

    if result["passes"]:
        return "PASSES: " + result["feedback"]
    return "NEEDS REVISION: " + result["feedback"]
