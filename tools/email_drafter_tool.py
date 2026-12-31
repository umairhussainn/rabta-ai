"""
Tool 4: Cold email drafter.

Takes everything the agent has learned about a company (from Tools 1-3)
and writes a personalized cold email via Gemini. The core design
problem this tool solves: LLMs default to generic, templated cold
emails unless the prompt actively forces specificity. So the prompt
below explicitly requires a reference to something concrete about the
company, and rejects vague filler.

Note: industry-specific tone adjustment (tech vs retail vs healthcare)
is a planned novelty feature layered on top of this tool later, not
built into this first pass — keeping this tool focused on "does it
write a real, personalized email" before adding tone variation.
"""
import re
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from config import GEMINI_API_KEY, GEMINI_MODEL, check_keys
from retry_utils import call_with_backoff
from llm_utils import extract_text
from tools.email_finder_tool import get_email_record

MAX_WORDS = 150

PROMPT_TEMPLATE = """Write a professional cold outreach email to {company_name}.

What they do (from research): {company_info}

What we're offering: {service_offering}

Rules — follow all of these:
- Maximum {max_words} words.
- You MUST reference something specific about {company_name}'s actual
  business from the research above. A generic email that could be
  sent to any company is a failure — be concrete.
- Include exactly one clear call to action.
- Professional but warm tone, not stiff or robotic.
- No subject line, no placeholders like [Name] — write it ready to send.
- Do NOT sign off: no closing line ("Best,", "Regards,") and no sender
  name. End right after the call to action — the signature is added
  separately.
- Do not invent facts about the company beyond what's given above. That
  includes growth, success, or problems they have: word a likely need as
  a possibility ("may", "could"), not a fact.
- Do not claim any past familiarity ("I've been following you", "I'm a
  fan of"). We only know what's in the research above.
- Do not propose a specific day or date for a call."""

_GREETING_RE = re.compile(r"^\s*(?:hi|hello|hey|dear|greetings)\b[^\n]{0,80}\n", re.IGNORECASE)


def _apply_greeting(email: str, company_name: str, recipient_email: str = "") -> str:
    """
    Makes the greeting match the address the email goes to: the person's
    first name when Hunter.io gave one, otherwise "Hi <company> team,".
    A live run addressed one person's inbox with "Hi TestCo team".
    Left untouched when no recipient address was passed.
    """
    if not (recipient_email or "").strip():
        return email
    record = get_email_record(recipient_email)
    name = record["first_name"] if record else ""
    greeting = f"Hi {name}," if name else f"Hi {company_name} team,"
    return f"{greeting}\n\n{_GREETING_RE.sub('', email, count=1).lstrip()}"

# Closings an LLM tends to append ("Best,\nAlex") despite the prompt
# rule above. Matched only at the very end of the draft, optionally
# followed by up to two short name/title lines, so a closing word used
# mid-email ("Thanks to your platform...") is never touched.
_SIGNOFF_RE = re.compile(
    r"\n\s*(best|best regards|kind regards|warm regards|warmly|regards|"
    r"many thanks|thanks|thank you|cheers|sincerely|all the best)\s*[,.!]?\s*"
    r"(\n[^\n]{0,60}){0,2}\s*$",
    re.IGNORECASE,
)


def _apply_signature(email: str, sender_name: str = "") -> str:
    """
    Deterministically controls the sign-off instead of trusting the
    LLM with it. A live run signed a draft "Best, Alex" — a sender
    name nobody gave it, which would have gone out under a made-up
    identity. Any trailing sign-off is stripped, then the real one is
    appended only if a sender name was actually provided.
    """
    body = _SIGNOFF_RE.sub("", email.rstrip()).rstrip()
    sender_name = (sender_name or "").strip()
    if sender_name:
        return f"{body}\n\nBest regards,\n{sender_name}"
    return body


def _get_llm(temperature: float = 0.4):
    """
    Separate factory function so tests can mock this instead of
    hitting the real Gemini API. temperature is moderate — cold
    emails need some natural variation but shouldn't ramble or
    invent unsupported claims.

    Uses a "-latest" alias (config.GEMINI_MODEL) rather than a pinned version like
    "gemini-1.5-flash" — Google retires specific versions on a
    rolling schedule (1.5 is already gone), and the alias always
    points at their current recommended Flash model.

    timeout is set explicitly — the SDK default is None (unlimited),
    which lets a hung network connection stall silently forever with
    no exception for retry_utils.call_with_backoff to catch.
    """
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=temperature,
        google_api_key=GEMINI_API_KEY,
        timeout=60,
    )


def _draft_raw(company_name: str, company_info: str, service_offering: str, revision_feedback: str = "") -> str:
    """
    Builds the prompt and calls the LLM. Separated from the
    @tool-decorated function so it's directly testable.
    """
    llm = _get_llm()
    prompt = PROMPT_TEMPLATE.format(
        company_name=company_name,
        company_info=company_info,
        service_offering=service_offering,
        max_words=MAX_WORDS,
    )
    if (revision_feedback or "").strip():
        prompt += f"\n- A previous draft was rejected. Fix this: {revision_feedback.strip()}"
    response = call_with_backoff(llm.invoke, prompt)
    # extract_text() handles both plain-string and list-of-blocks
    # response shapes — a live bug hit exactly this: Gemini returned
    # content as a list, and plain .content.strip() raised
    # "'list' object has no attribute 'strip'".
    return extract_text(response.content).strip()


@tool
def draft_cold_email(
    company_name: str,
    company_info: str,
    service_offering: str,
    sender_name: str,
    recipient_email: str = "",
    revision_feedback: str = "",
) -> str:
    """
    Draft a personalized cold email for a company.
    Input: company name, what they do (from prior research), what
    service/product is being offered, and sender_name — the user's
    name exactly as given in the request, used for the sign-off (pass
    "" if the user gave none; never make one up). Also pass
    recipient_email, the address this email will go to, so the
    greeting matches it, and, when redrafting, revision_feedback:
    the critique's feedback on the previous draft.
    Output: a complete, ready-to-send cold email under 150 words that
    references something specific about the company. If the LLM key
    isn't set or the call fails, returns a clear message instead of
    raising — so one drafting failure doesn't stop the agent from
    reporting the companies it already found.
    """
    missing = check_keys(["GEMINI_API_KEY"], values={"GEMINI_API_KEY": GEMINI_API_KEY})
    if missing:
        return (
            f"Missing required key(s): {', '.join(missing)}. "
            "Add them to your .env file. Cannot draft email without an LLM key."
        )

    if not company_name or not company_info:
        return "Insufficient company information to draft a personalized email. Skipping."

    try:
        email = _draft_raw(company_name, company_info, service_offering, revision_feedback)
    except Exception as e:
        return f"Email drafting failed for {company_name}: {e}. Skipping this one."

    if not email:
        return f"Email drafting returned empty content for {company_name}. Skipping this one."

    return _apply_signature(_apply_greeting(email, company_name, recipient_email), sender_name)
