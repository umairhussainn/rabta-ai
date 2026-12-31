"""
Streamlit frontend for Rabta AI.

Laid out as a three-tab dashboard rather than one long scrolling page:
- Search: the actual agent run — query input, live reasoning trace,
  results.
- History: persisted past runs (SQLite via storage.py), browsable
  without re-running anything.
- Evaluation: reads whatever's accumulated in evaluation/results.jsonl
  (see evaluation/run_eval.py) and shows the measured performance
  metrics live in the app, not just in a README table.

Design choices carried over from the single-page version:
- Checks for required keys (Gemini, SerpAPI) up front and shows a
  clear warning banner instead of letting a run fail deep inside the
  agent with a confusing error. Hunter.io is optional.
- Uses the agent graph's .stream() (not .invoke()) so the "live
  reasoning" panel is real streaming, not a fake spinner.
- A failed history save never blocks the run — the user already has
  their results on screen regardless of whether the write succeeds.
"""
import sys
import os
import re
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from langgraph.errors import GraphRecursionError
from config import check_keys
from retry_utils import is_quota_error, is_transient_error
from storage import init_db, save_session, get_all_sessions
from tools.results_organizer_tool import email_label
from evaluation.summarize import load_results, compute_metrics, count_excluded_by_version
from app.agent import build_agent, RECURSION_LIMIT, extract_text, PROMPT_VERSION

init_db()

st.set_page_config(page_title="Rabta AI", page_icon="🤝", layout="centered")

# Small refinements the theme file (.streamlit/config.toml) can't express.
# Static CSS only: no user or scraped text is ever placed in raw HTML.
st.html("""
<style>
  [data-testid="stMainBlockContainer"] { max-width: 920px; padding-top: 3rem; }
  [data-testid="stMainBlockContainer"] h1 { letter-spacing: -0.02em; padding-bottom: 0; }
  [data-testid="stTab"] { padding-right: 0.75rem; }
  /* Drafts sit in a code block for its copy button, but should read like an email. */
  [data-testid="stCode"] code, [data-testid="stCode"] code * {
    font-family: "Source Sans", "Source Sans Pro", sans-serif; font-size: 1rem; line-height: 1.6;
  }
</style>
""")

st.title("Rabta AI")
st.caption("Find Pakistani companies, research them, and draft outreach worth reading.")

with st.sidebar:
    st.subheader("How it works")
    st.markdown(
        "1. **Search** for companies or job openings\n"
        "2. **Confirm** each one is in your city\n"
        "3. **Read** its website and find an email\n"
        "4. **Draft** a personal email and check it"
    )
    st.subheader("Connections")
    for _label, _key_name in (("Gemini", "GEMINI_API_KEY"), ("SerpAPI", "SERPAPI_KEY"), ("Hunter.io", "HUNTER_API_KEY")):
        if check_keys([_key_name]):
            st.markdown(f":orange[:material/radio_button_unchecked:] {_label}: no key")
        else:
            st.markdown(f":green[:material/check_circle:] {_label}: key added")
    st.caption("Nothing is sent for you. Review each draft, then send it yourself.")


def render_key_status():
    """Shows a clear banner if required keys are missing, before the user wastes a run finding out."""
    missing_required = check_keys(["GEMINI_API_KEY", "SERPAPI_KEY"])
    missing_optional = check_keys(["HUNTER_API_KEY"])

    if missing_required:
        st.warning(
            f"Missing required key(s): {', '.join(missing_required)}. "
            "Add them to your .env file before running the agent."
        )
    if missing_optional:
        st.info(
            "HUNTER_API_KEY not set — email finding will use pattern guesses "
            "(info@, contact@, etc.) instead of verified lookups. This is optional."
        )


_MD_SPECIAL_RE = re.compile(r"([\\`*_{}\[\]()#+!|<>~$:])")


def _plain(text) -> str:
    """Escapes Markdown, so scraped or typed text shows as written on one line."""
    return _MD_SPECIAL_RE.sub(r"\\\1", " ".join(str(text).split()))


# Tool name -> (what the live log says it is doing, the argument worth showing)
_STEP_LABELS = {
    "search_pakistani_companies": ("Searching for companies", "query"),
    "search_job_postings": ("Searching job boards", "query"),
    "verify_company_location": ("Checking location", "company_name"),
    "scrape_company_website": ("Reading website", "url"),
    "find_company_email": ("Looking up email", "domain"),
    "draft_cold_email": ("Drafting email", "company_name"),
    "critique_email": ("Reviewing draft", "company_name"),
    "organize_results": ("Preparing results", None),
}


def _step_title(name: str, args: dict) -> str:
    label, arg = _STEP_LABELS.get(name, (name, None))
    subject = args.get(arg) if arg else None
    return f"**{_plain(label)}**" + (f" · {_plain(subject)}" if subject else "")


def describe_step(message, tool_call_registry: dict) -> str | None:
    """
    Turns one message from the agent graph's stream into readable lines
    for the live activity panel. Each result names the call it answers,
    since the agent often runs several calls at once. Returns None for
    messages not worth showing.
    """
    msg_type = type(message).__name__

    if msg_type == "AIMessage":
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            return "\n\n".join(
                f":material/arrow_forward: {_step_title(tc['name'], tc['args'])}" for tc in tool_calls
            )
        # The final answer is shown as result cards, not repeated here.
        return None

    if msg_type == "ToolMessage":
        name, args = tool_call_registry.get(getattr(message, "tool_call_id", None), ("Result", {}))
        content = str(message.content)
        preview = content[:300] + ("..." if len(content) > 300 else "")
        return f":material/check: {_step_title(name, args)}  \n:gray[{_plain(preview)}]"

    return None


def new_messages(messages: list, seen: dict) -> list:
    """
    Returns the messages not handled yet, in order. Parallel tool calls
    all land in one stream step, so looking only at the last message
    (as this app once did) silently dropped every other result.
    `seen` keeps the message objects themselves so an id() is never reused.
    """
    fresh = []
    for m in messages:
        key = getattr(m, "tool_call_id", None) or getattr(m, "id", None) or id(m)
        if key not in seen:
            seen[key] = m
            fresh.append(m)
    return fresh


_BLOCK_RE = re.compile(
    r"^Company:[ ]*(?P<company>[^\n]*)"
    r"(?:\nWebsite:[ ]*(?P<website>[^\n]*))?"
    r"(?:\nEmail(?: info)?:[ ]*(?P<email>[^\n]*))?"
    r"(?:\nSummary:[ ]*(?P<summary>.*?))?"
    r"(?:\nDraft email:[ ]*(?P<draft>.*))?$",
    re.DOTALL,
)


def parse_result_block(block: str) -> dict | None:
    """Splits one organize_results block into its fields, or None if it isn't one."""
    match = _BLOCK_RE.match(block.strip())
    return {k: (v or "").strip() for k, v in match.groupdict().items()} if match else None


def _render_card(r: dict):
    with st.container(border=True):
        st.markdown(f"#### {_plain(r['company'])}")

        email, _, label = r["email"].partition(" (")
        label = label.removesuffix(")")
        with st.container(horizontal=True, vertical_alignment="center"):
            if re.fullmatch(r"[^\s@]+@[^\s@]+", email):
                st.markdown(f":material/mail: {_plain(email)}")
                if label.startswith("verified by Hunter.io"):
                    st.badge(label.capitalize().replace("hunter.io", "Hunter.io"), color="green")
                else:
                    # Includes older saved runs, whose plain "verified" label
                    # was never backed by Hunter's verification status.
                    detail = label.removeprefix("not verified") if label.startswith("not verified") else ""
                    st.badge(f"Not verified{detail}", color="orange")
            else:
                st.markdown(f":material/mail: {_plain(r['email'] or 'No email found')}")
            if re.fullmatch(r"https?://[^\s()<>\[\]]+", r["website"]):
                st.markdown(f":material/language: [{_plain(_extract_domain(r['website']))}]({r['website']})")

        if r["summary"]:
            st.markdown(_plain(r["summary"]))
        if r["draft"]:
            st.caption("Draft email")
            st.code(r["draft"], language=None, wrap_lines=True)


def render_results_as_cards(final_output: str):
    """
    Shows the organizer tool's '---'-separated blocks as cards. Text
    that doesn't match the expected shape (e.g. the agent never called
    organize_results) is shown as it is, never hidden just because
    formatting didn't go as planned.
    """
    for block in re.split(r"\n\s*---\s*\n(?=\s*(?:Company|Note):)", final_output):
        if not block.strip():
            continue
        parsed = parse_result_block(block)
        if parsed:
            _render_card(parsed)
        else:
            st.markdown(block)


def _format_time(iso: str) -> str:
    """'2026-12-30T18:01:59+00:00' -> '30 Dec 2026, 23:01' in this computer's time zone."""
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return str(iso)


def _extract_domain(url: str) -> str:
    """Extracts the bare domain from a URL, e.g. 'activekeysolutions.com' from 'https://activekeysolutions.com/'."""
    if not url:
        return ""
    match = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return (match.group(1) if match else url).lower()


def _name_matches_domain(domain: str, company_name: str, company_info: str) -> bool:
    """
    Heuristic: true if the domain's name portion (before the first
    dot) appears, case-insensitively and with spaces/hyphens/
    underscores stripped from both sides, in the company's name or
    description. E.g. domain "activekeysolutions.com" → name part
    "activekeysolutions" matches company_name "ActiveKey Solutions".
    """
    if not domain:
        return False
    name_part = domain.split(".")[0].replace("-", "").replace("_", "")
    if not name_part:
        return False
    haystack = (company_name + " " + company_info).lower().replace(" ", "").replace("-", "").replace("_", "")
    return name_part in haystack


def track_partial_progress(last_message, tool_call_registry: dict, partial_results: dict, tracking_state: dict) -> None:
    """
    Incrementally builds up partial_results (keyed by company_name) as
    the stream progresses, using ToolMessage.tool_call_id to precisely
    link each result back to the specific tool call that produced it.

    This exists because a real run was observed to fully draft and
    critique-pass an email for one company, then get interrupted by a
    quota error before organize_results ever ran — and that completed,
    already-paid-for work was simply discarded, with no way to see or
    save it. Tracking progress as it happens means an interruption
    loses only the *unfinished* companies, not everything.

    website/email association uses domain-name matching against every
    scrape/email-lookup seen so far (tracking_state["scraped_websites"]
    and ["email_lookups"], both lists, never overwritten) — NOT a
    "most recently seen" heuristic. An earlier version used "most
    recent", which silently breaks whenever the agent batches several
    companies' tool calls together in a single step (a real, observed
    pattern — e.g. three scrape_company_website calls issued at once) — 
    "most recent" would then attribute the wrong website/email to a
    company. Searching by domain-name match instead means a company's
    own scrape/lookup is found correctly regardless of batching.

    This still trades recall for precision: if the domain doesn't
    share any text with the company's name or description (e.g. a
    company named "Liquid Technologies" using the domain
    "liqteq.com" — a real case seen in testing), no match is found
    and the field is reported as "Not found" rather than guessed —
    consistent with this project's approach elsewhere of never
    presenting an uncertain value as if it were certain.
    """
    msg_type = type(last_message).__name__

    if msg_type == "AIMessage":
        for tc in getattr(last_message, "tool_calls", None) or []:
            tool_call_registry[tc["id"]] = (tc["name"], tc["args"])
        return

    if msg_type != "ToolMessage":
        return

    call_id = getattr(last_message, "tool_call_id", None)
    if call_id is None or call_id not in tool_call_registry:
        return

    tool_name, args = tool_call_registry[call_id]
    content = str(last_message.content)

    if tool_name == "scrape_company_website":
        url = args.get("url", "")
        tracking_state.setdefault("scraped_websites", []).append((_extract_domain(url), url))
    elif tool_name == "find_company_email":
        domain = (args.get("domain") or "").strip().lower().replace("https://", "").replace("http://", "").rstrip("/")
        tracking_state.setdefault("email_lookups", []).append((domain, content))
    elif tool_name == "draft_cold_email":
        company_name = args.get("company_name")
        if company_name:
            company_info = args.get("company_info", "")

            website = "Not found"
            for domain, url in tracking_state.get("scraped_websites", []):
                if _name_matches_domain(domain, company_name, company_info):
                    website = url
                    break

            email_info = "Not found"
            recipient = (args.get("recipient_email") or "").strip()
            if recipient:
                # The agent said exactly where this draft goes; no matching needed.
                email_info = f"{recipient} ({email_label(recipient)})"
            else:
                for domain, info in tracking_state.get("email_lookups", []):
                    if _name_matches_domain(domain, company_name, company_info):
                        email_info = info
                        break

            partial_results.setdefault(company_name, {})
            partial_results[company_name].update({
                "company_name": company_name,
                "company_summary": company_info,
                "draft_email": content,
                "website": website,
                "email_info": email_info,
            })
    elif tool_name == "critique_email":
        company_name = args.get("company_name")
        if company_name in partial_results and content.strip().upper().startswith("PASSES"):
            partial_results[company_name]["critique_passed"] = True


def format_partial_results(partial_results: dict) -> str:
    """
    Formats companies that fully completed (drafted AND passed
    critique) into the same '---'-separated card format
    organize_results produces, so render_results_as_cards displays
    them identically to a normal successful run. Companies that were
    only partway done (e.g. scraped but never drafted) are correctly
    excluded — a half-finished result isn't safe to present as done.
    """
    ready = [r for r in partial_results.values() if r.get("critique_passed")]
    if not ready:
        return ""

    blocks = []
    for r in ready:
        blocks.append(
            f"Company: {r['company_name']}\n"
            f"Website: {r.get('website', 'Not found')}\n"
            f"Email info: {r.get('email_info', 'Not found')}\n"
            f"Summary: {r.get('company_summary', '')}\n"
            f"Draft email: {r.get('draft_email', '')}"
        )
    return "\n\n---\n\n".join(blocks)


tab_search, tab_history, tab_eval = st.tabs(
    [":material/search: Search", ":material/history: History", ":material/monitoring: Evaluation"]
)

# ---------------------------------------------------------------- Search tab
with tab_search:
    render_key_status()

    query = st.text_area(
        "What companies are you looking for?",
        placeholder="Find 2 EdTech startups in Lahore and draft cold emails",
        help="Say how many, what kind of business, and which city. Job and internship searches work too.",
        height=90,
    )

    col_service, col_name = st.columns(2)
    service = col_service.text_input(
        "What are you offering?",
        placeholder="AI chatbot development",
    )
    sender_name = col_name.text_input(
        "Your name (signs the emails)",
        placeholder="Your full name",
        help="Drafts end with 'Best regards, <your name>'. Leave blank for no signature, never a made-up name.",
    )

    run_clicked = st.button("Run Agent", type="primary", icon=":material/play_arrow:")

    if run_clicked:
        missing_required = check_keys(["GEMINI_API_KEY", "SERPAPI_KEY"])
        if missing_required:
            st.error(f"Cannot run — missing key(s): {', '.join(missing_required)}.")
        elif not query.strip():
            st.error("Please describe what companies you're looking for.")
        else:
            full_input = (
                f"{query.strip()}. What we're offering: {service.strip() or 'not specified'}. "
                f"Sender name: {sender_name.strip() or '(none given)'}"
            )

            with st.status("Researching. This can take a few minutes.", expanded=True) as status:
                reasoning_log = st.empty()
                log_lines = []

                graph = build_agent()
                final_output = ""
                organized_output = ""
                seen_messages: dict = {}
                hit_recursion_limit = False
                hit_quota_error = False
                hit_service_error = False
                quota_error_message = ""

                # Tracks companies that fully complete (drafted +
                # critique-passed) as the run progresses, so an
                # interruption doesn't discard real, already-paid-for
                # work — see track_partial_progress()'s docstring.
                tool_call_registry: dict = {}
                partial_results: dict = {}
                tracking_state: dict = {}

                try:
                    for step in graph.stream(
                        {"messages": [{"role": "user", "content": full_input}]},
                        config={"recursion_limit": RECURSION_LIMIT},
                        stream_mode="values",
                    ):
                        for message in new_messages(step.get("messages", []), seen_messages):
                            track_partial_progress(message, tool_call_registry, partial_results, tracking_state)
                            line = describe_step(message, tool_call_registry)
                            if line:
                                log_lines.append(line)
                                reasoning_log.markdown("\n\n".join(log_lines))

                            kind = type(message).__name__
                            if kind == "AIMessage" and message.content and not message.tool_calls:
                                final_output = extract_text(message.content)
                            elif kind == "ToolMessage" and str(message.content).startswith("Company:"):
                                call = tool_call_registry.get(message.tool_call_id)
                                if call and call[0] == "organize_results":
                                    organized_output = str(message.content)
                    # Prefer the tool's own output: the model's closing message
                    # is a retyped copy, which can alter addresses or labels.
                    final_output = organized_output or final_output
                    status.update(label="Research complete", state="complete", expanded=False)
                except GraphRecursionError:
                    hit_recursion_limit = True
                except Exception as e:
                    # The main agent's reasoning step (unlike the tool
                    # calls) isn't wrapped by retry_utils, since safely
                    # injecting a retry into LangGraph's internal model
                    # node wasn't something that could be verified
                    # without a live key. A genuine daily-quota
                    # exhaustion (not a transient blip — those already
                    # get retried inside the tools) still needs to
                    # surface as a clear message here rather than a
                    # raw traceback, which is what happened live before
                    # this was added.
                    if is_quota_error(e):
                        hit_quota_error = True
                        quota_error_message = str(e)
                    elif is_transient_error(e):
                        # A 503 overload or a dropped connection that
                        # outlasted the client's own retries.
                        hit_service_error = True
                        quota_error_message = str(e)
                    else:
                        raise
                if hit_recursion_limit or hit_quota_error or hit_service_error:
                    status.update(label="Run interrupted", state="error", expanded=False)

            if hit_recursion_limit or hit_quota_error or hit_service_error:
                partial_output = format_partial_results(partial_results)

                if hit_recursion_limit:
                    st.warning(
                        f"This request needed more reasoning steps than the current limit "
                        f"({RECURSION_LIMIT}) allows. This tends to happen with larger "
                        "requests — many companies at once, or a broad query that returns "
                        "a lot to research. Try asking for fewer companies (2-3) or a "
                        "narrower request."
                    )
                elif hit_service_error:
                    st.warning(
                        "Gemini is temporarily unreachable (a Google-side overload or a "
                        "dropped connection) — this isn't your quota or setup. It usually "
                        "clears within minutes; if it keeps happening, check your internet "
                        "or VPN. Tool results from this run are cached for ~10 minutes, so "
                        "a re-run won't repeat the searches."
                    )
                    with st.expander("Technical details"):
                        st.code(quota_error_message)
                else:
                    st.error(
                        "Gemini's daily free-tier quota (20 requests/day) appears to be "
                        "exhausted. This isn't a bug in the app — it's Google's rate limit. "
                        "Wait for it to reset (usually ~24h) or upgrade your Gemini plan, "
                        "then try again."
                    )
                    with st.expander("Technical details"):
                        st.code(quota_error_message)

                if partial_output:
                    n = sum(1 for r in partial_results.values() if r.get("critique_passed"))
                    st.success(f"{n} compan{'y' if n == 1 else 'ies'} fully completed before the interruption — shown below, and saved to History.")
                    render_results_as_cards(partial_output)
                    save_session(f"{query.strip()} (interrupted run — partial results)", service.strip(), partial_output)

                if log_lines:
                    st.caption("Open “Run interrupted” above for the full reasoning log.")
            elif not final_output.strip():
                st.warning("The agent finished without returning any results. Try running it again.")
            else:
                st.subheader("Results")
                st.caption("Check each address and draft before you send anything.")
                render_results_as_cards(final_output)

                save_session(query.strip(), service.strip(), final_output)

# --------------------------------------------------------------- History tab
with tab_history:
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.caption("Every run is saved on this computer.")
        if st.button("Refresh", key="history_refresh", icon=":material/refresh:"):
            st.rerun()

    past_sessions = get_all_sessions(limit=50)
    if not past_sessions:
        st.caption("No runs yet. Results from the Search tab will show up here.")
    else:
        for entry in past_sessions:
            with st.container(border=True):
                st.markdown(f"**{_plain(entry['query'])}**")
                st.caption(
                    f"{_format_time(entry['created_at'])} · "
                    f"Offering: {_plain(entry['service_offering'] or 'not specified')}"
                )
                with st.expander("View results"):
                    render_results_as_cards(entry["output"] or "")

# ------------------------------------------------------------ Evaluation tab
with tab_eval:
    eval_records = load_results()
    excluded = count_excluded_by_version(eval_records, PROMPT_VERSION)
    metrics = compute_metrics(eval_records, filter_version=PROMPT_VERSION)

    if metrics["total_queries"] == 0:
        st.caption(
            "No evaluation results yet. Run `python evaluation/run_eval.py` from the "
            "project root to evaluate the agent against the fixed query set, then "
            "come back to this tab."
        )
        if excluded > 0:
            st.caption(
                f"({excluded} result(s) exist from a previous prompt version and are "
                "excluded — the system prompt has changed since they ran.)"
            )
    else:
        st.caption(
            f"Measured against {metrics['total_queries']} queries under the current "
            f"prompt (`{PROMPT_VERSION}`)."
        )
        if excluded > 0:
            st.info(
                f"{excluded} additional result(s) were recorded under a different or "
                "untagged prompt version and are excluded from these metrics, since "
                "they no longer measure the current agent."
            )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Task completion", f"{metrics['completion_rate_pct']}%")
        col2.metric("Error rate", f"{metrics['error_rate_pct']}%")
        col3.metric(
            "Avg. latency",
            f"{metrics['avg_latency_seconds']}s" if metrics["avg_latency_seconds"] is not None else "N/A",
        )
        col4.metric(
            "Avg. tool calls",
            metrics["avg_tool_calls"] if metrics["avg_tool_calls"] is not None else "N/A",
        )

        st.subheader("Results by query")
        current_version_records = [r for r in eval_records if r.get("prompt_version") == PROMPT_VERSION]
        table_rows = [
            {
                "id": r.get("id"),
                "category": r.get("category"),
                "query": (r.get("query") or "")[:60],
                "success": r.get("success"),
                "reached organize_results": r.get("organize_results_called"),
                "latency (s)": r.get("latency_seconds"),
                "tool calls": r.get("tool_call_count"),
            }
            for r in current_version_records
        ]
        st.dataframe(table_rows, width="stretch", hide_index=True)

        st.caption(
            "Personalization quality is scored manually, not automatically — see "
            "`evaluation/manual_scores_template.csv` (generated by `evaluation/summarize.py`) "
            "and the README's Evaluation section for why."
        )
