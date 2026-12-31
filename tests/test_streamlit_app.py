"""
Tests for app/streamlit_app.py.

Uses Streamlit's AppTest to actually run the app script in-process and
inspect what it rendered — this is a real test of the app, not just a
syntax check, but it doesn't spin up a browser or make any network
calls. Since GEMINI_API_KEY/SERPAPI_KEY aren't set in this
environment, these tests exercise exactly the "keys missing" path a
new user hits before adding their own .env — which is good coverage
for where this project actually is right now.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Pin the "no keys configured" state regardless of the developer's real
# .env: set before config is imported, and load_dotenv never overrides
# a variable that's already set, so these tests stay offline and
# deterministic even on a machine with live keys.
for _key_name in ("GEMINI_API_KEY", "SERPAPI_KEY", "HUNTER_API_KEY"):
    os.environ[_key_name] = ""

from streamlit.testing.v1 import AppTest
from app.streamlit_app import track_partial_progress, format_partial_results

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "streamlit_app.py")


def test_app_runs_without_crashing():
    """Confirms the app script executes top-to-bottom without raising."""
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert not at.exception
    print("PASS: app runs without crashing")


def test_title_and_inputs_render():
    """Confirms the core UI elements (title, query box, service + sender name inputs, run button) are present."""
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert "Rabta AI" in at.title[0].value
    assert len(at.text_area) == 1
    assert len(at.text_input) == 2  # offering + sender name
    button_labels = [b.label for b in at.button]
    assert any("Run Agent" in label for label in button_labels)
    print("PASS: title, query box, service + sender name inputs, and run button all render")


def test_missing_key_warning_shown():
    """
    Confirms the key-status banner fires correctly when required keys
    aren't set — this is the exact state the project is in right now
    (no keys yet), so this test documents current real behavior.
    """
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    warnings = [w.value for w in at.warning]
    assert any("GEMINI_API_KEY" in w for w in warnings)
    assert any("SERPAPI_KEY" in w for w in warnings)
    print("PASS: missing required key warning correctly shown with no .env set")


def test_run_blocked_with_missing_keys():
    """Confirms clicking Run without required keys shows an error and does not attempt to build/run the agent."""
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    at.text_area[0].set_value("Find 3 fintech startups in Karachi")
    at.button[0].click().run()
    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("missing key" in e.lower() for e in errors)
    print("PASS: run correctly blocked with a clear error when required keys are missing")


def test_empty_query_shows_error_when_keys_present():
    """
    Confirms the empty-query validation itself works, independent of
    the key check — simulates keys being present so we isolate this
    specific validation path.
    """
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)

    # Simulate keys being present by patching check_keys within the
    # running app's module namespace, so we test the empty-query path
    # specifically rather than always hitting the missing-key path.
    at.session_state["_test_override"] = True
    from unittest.mock import patch
    with patch("config.check_keys", return_value=[]):
        at.button[0].click().run()

    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("describe what companies" in e.lower() for e in errors)
    print("PASS: empty query correctly blocked with a clear error once keys are present")


def test_history_tab_shows_no_runs_message_when_empty():
    """Confirms the History tab shows a clear empty state when no sessions are persisted yet."""
    from unittest.mock import patch
    at = AppTest.from_file(APP_PATH)
    with patch("storage.get_all_sessions", return_value=[]):
        at.run(timeout=15)
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any("No runs yet" in c for c in captions)
    print("PASS: History tab shows a clear empty state with no persisted sessions")


def test_history_tab_displays_persisted_sessions():
    """
    Confirms sessions returned by storage.get_all_sessions actually
    render in the History tab — verifies the SQLite-backed history
    wiring, not just that the function gets called.
    """
    from unittest.mock import patch
    fake_sessions = [
        {
            "id": 1,
            "query": "Find 3 fintech startups in Karachi",
            "service_offering": "AI services",
            "output": "Company: TestCo...",
            "created_at": "2026-08-18T10:00:00+00:00",
        }
    ]
    at = AppTest.from_file(APP_PATH)
    with patch("storage.get_all_sessions", return_value=fake_sessions):
        at.run(timeout=15)
    assert not at.exception
    markdown_values = [m.value for m in at.markdown]
    assert any("Find 3 fintech startups" in m for m in markdown_values)
    print("PASS: persisted sessions from SQLite render in the History tab")


def test_tabs_render():
    """Confirms all three dashboard tabs are present."""
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert not at.exception
    tab_labels = [t.label for t in at.tabs]
    assert [label.split()[-1] for label in tab_labels] == ["Search", "History", "Evaluation"]
    print("PASS: all three dashboard tabs render in order")


def test_evaluation_tab_shows_empty_state():
    """Confirms the Evaluation tab gives a clear next step when no evaluation results exist yet."""
    from unittest.mock import patch
    at = AppTest.from_file(APP_PATH)
    with patch("evaluation.summarize.load_results", return_value=[]):
        at.run(timeout=15)
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any("run_eval.py" in c for c in captions)
    print("PASS: Evaluation tab shows a clear empty state with no results yet")


def test_evaluation_tab_shows_metrics_when_results_exist():
    """Confirms real evaluation results render as metrics in the Evaluation tab, not just get loaded silently."""
    from unittest.mock import patch
    from app.agent import PROMPT_VERSION
    fake_records = [
        {
            "id": "company_01", "category": "company", "query": "Find EdTech startups",
            "success": True, "organize_results_called": True,
            "latency_seconds": 12.0, "tool_call_count": 5,
            "prompt_version": PROMPT_VERSION,
        },
        {
            "id": "company_02", "category": "company", "query": "Find fintech companies",
            "success": True, "organize_results_called": True,
            "latency_seconds": 18.0, "tool_call_count": 7,
            "prompt_version": PROMPT_VERSION,
        },
    ]
    at = AppTest.from_file(APP_PATH)
    with patch("evaluation.summarize.load_results", return_value=fake_records):
        at.run(timeout=15)
    assert not at.exception
    metric_values = [m.value for m in at.get("metric")]
    assert "100.0%" in metric_values  # completion rate
    print("PASS: Evaluation tab renders real computed metrics from results")


def test_evaluation_tab_warns_about_stale_prompt_version_results():
    """Confirms results tagged with a different prompt version are excluded and clearly flagged, not silently dropped without explanation."""
    from unittest.mock import patch
    fake_records = [
        {
            "id": "old_01", "category": "company", "query": "An old query",
            "success": True, "organize_results_called": True,
            "latency_seconds": 5.0, "tool_call_count": 3,
            "prompt_version": "definitely_not_the_current_version",
        },
    ]
    at = AppTest.from_file(APP_PATH)
    with patch("evaluation.summarize.load_results", return_value=fake_records):
        at.run(timeout=15)
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any("excluded" in c.lower() and "1" in c for c in captions)
    print("PASS: stale prompt-version results are excluded and clearly flagged, not silently dropped")


def test_recursion_limit_error_shows_clear_warning_not_a_crash():
    """
    Confirms a GraphRecursionError mid-run (the exact failure hit live
    when a request needed more steps than the configured limit) is
    caught and shown as a clear, actionable warning — not a raw
    traceback — and that whatever partial reasoning happened before
    the limit is still shown rather than silently discarded.
    """
    from unittest.mock import patch
    from langgraph.errors import GraphRecursionError
    from langchain_core.messages import AIMessage

    class FakeGraphThatHitsRecursionLimit:
        def stream(self, *args, **kwargs):
            yield {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "search_pakistani_companies", "args": {"query": "test"}, "id": "1"}],
                    )
                ]
            }
            raise GraphRecursionError("Recursion limit of 60 reached without hitting a stop condition.")

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    with patch("config.check_keys", return_value=[]):
        with patch("app.agent.build_agent", return_value=FakeGraphThatHitsRecursionLimit()):
            at.text_area[0].set_value("Find 10 companies in every city in Pakistan")
            at.button[0].click().run(timeout=15)

    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("more reasoning steps" in w.lower() for w in warnings)
    captions = [c.value for c in at.caption]
    assert any("reasoning log" in c.lower() for c in captions)
    print("PASS: a GraphRecursionError shows a clear warning with partial progress, not a raw crash")


def test_quota_error_mid_run_shows_clear_message_not_a_crash():
    """
    Confirms a genuine Gemini quota-exhaustion error bubbling from the
    main agent reasoning step (the exact failure hit live — a 429
    RESOURCE_EXHAUSTED crashing the whole Streamlit script with a raw
    traceback) is now caught and shown as a clear, actionable message
    instead. This gap existed even after GraphRecursionError was
    handled, since that only covered one specific exception type, not
    a raw quota error from the same code path.
    """
    from unittest.mock import patch
    from langchain_core.messages import AIMessage

    class FakeGraphThatHitsQuotaLimit:
        def stream(self, *args, **kwargs):
            yield {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "search_pakistani_companies", "args": {"query": "test"}, "id": "1"}],
                    )
                ]
            }
            raise Exception(
                "Error calling model 'gemini-flash-latest' (RESOURCE_EXHAUSTED): "
                "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
                "generativelanguage.googleapis.com/generate_content_free_tier_requests"
            )

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    with patch("config.check_keys", return_value=[]):
        with patch("app.agent.build_agent", return_value=FakeGraphThatHitsQuotaLimit()):
            at.text_area[0].set_value("Find 3 EdTech startups in Lahore")
            at.button[0].click().run(timeout=15)

    assert not at.exception
    errors = [e.value for e in at.error]
    assert any("daily free-tier quota" in e.lower() for e in errors)
    print("PASS: a genuine quota-exhaustion error shows a clear message, not a raw crash")


def test_completed_company_is_saved_when_quota_interrupts_the_run():
    """
    Replicates the exact real scenario hit in live testing: a company
    is fully drafted and passes critique, then a quota error
    interrupts the run before organize_results ever gets called. Before
    this fix, that completed work was simply discarded — not shown, not
    saved. Confirms it now renders as a result card AND gets saved to
    History, distinctly marked as an interrupted run.
    """
    from unittest.mock import patch
    from langchain_core.messages import AIMessage, ToolMessage

    class FakeGraphCompletesOneCompanyThenHitsQuota:
        def stream(self, *args, **kwargs):
            # Step 1: agent drafts an email for TestCo
            yield {"messages": [AIMessage(
                content="",
                tool_calls=[{
                    "name": "draft_cold_email",
                    "args": {
                        "company_name": "TestCo",
                        "company_info": "TestCo builds AI products.",
                        "service_offering": "AI/ML engineering",
                    },
                    "id": "call_draft_1",
                }],
            )]}
            yield {"messages": [ToolMessage(
                content="Hi TestCo team, impressive AI products. Want to chat?",
                tool_call_id="call_draft_1",
            )]}
            # Step 2: agent critiques it, and it passes
            yield {"messages": [AIMessage(
                content="",
                tool_calls=[{
                    "name": "critique_email",
                    "args": {
                        "company_name": "TestCo",
                        "draft_email": "Hi TestCo team, impressive AI products. Want to chat?",
                        "company_info": "TestCo builds AI products.",
                    },
                    "id": "call_critique_1",
                }],
            )]}
            yield {"messages": [ToolMessage(
                content="PASSES: passes all checks",
                tool_call_id="call_critique_1",
            )]}
            # Step 3: quota runs out before organize_results is ever called
            raise Exception(
                "Error calling model 'gemini-flash-latest' (RESOURCE_EXHAUSTED): "
                "429 RESOURCE_EXHAUSTED. Quota exceeded."
            )

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    with patch("config.check_keys", return_value=[]):
        with patch("app.agent.build_agent", return_value=FakeGraphCompletesOneCompanyThenHitsQuota()):
            with patch("storage.save_session") as mock_save_session:
                at.text_area[0].set_value("Find AI startups in Lahore")
                at.button[0].click().run(timeout=15)

    assert not at.exception

    # The completed company must render as a result, not be silently dropped.
    markdown_values = [m.value for m in at.markdown]
    assert any("TestCo" in m for m in markdown_values)

    # It must also be saved to history, clearly marked as an interrupted run.
    mock_save_session.assert_called_once()
    saved_query = mock_save_session.call_args.args[0]
    saved_output = mock_save_session.call_args.args[2]
    assert "interrupted" in saved_query.lower()
    assert "TestCo" in saved_output
    print("PASS: a company completed before a quota interruption is shown as a result AND saved to history")


def test_partial_tracking_correctly_associates_companies_under_batched_parallel_calls():
    """
    Regression test for a real flaw found in code review: an earlier
    version of track_partial_progress used a "most recently seen"
    heuristic for website/email association, which silently breaks
    when the agent batches multiple companies' tool calls together in
    a single step (a real, observed pattern in live traces). This
    simulates exactly that — two companies' scrapes and email lookups
    interleaved before either company is drafted — and confirms each
    draft still gets its OWN correct website/email, not the other
    company's, or whichever was simply seen last.
    """
    from langchain_core.messages import AIMessage, ToolMessage

    tool_call_registry = {}
    partial_results = {}
    tracking_state = {}

    def send(msg):
        track_partial_progress(msg, tool_call_registry, partial_results, tracking_state)

    # Batch: both companies' websites scraped together in one step.
    send(AIMessage(content="", tool_calls=[
        {"name": "scrape_company_website", "args": {"url": "https://activekeysolutions.com/"}, "id": "scrape_a"},
        {"name": "scrape_company_website", "args": {"url": "https://snskies.com/"}, "id": "scrape_b"},
    ]))
    send(ToolMessage(content="Company info: ActiveKey page", tool_call_id="scrape_a"))
    send(ToolMessage(content="Company info: SNSKIES page", tool_call_id="scrape_b"))

    # Batch: both companies' emails looked up together in one step.
    send(AIMessage(content="", tool_calls=[
        {"name": "find_company_email", "args": {"domain": "activekeysolutions.com"}, "id": "email_a"},
        {"name": "find_company_email", "args": {"domain": "snskies.com"}, "id": "email_b"},
    ]))
    send(ToolMessage(content="Verified: info@activekeysolutions.com", tool_call_id="email_a"))
    send(ToolMessage(content="Verified: enquiries@snskies.com", tool_call_id="email_b"))

    # Now drafts happen — SNSKIES first, THEN ActiveKey (out of order
    # relative to the scrapes above) — the exact scenario where a
    # "most recent" heuristic would attribute ActiveKey's data to
    # SNSKIES, since ActiveKey's scrape/email were seen more recently.
    send(AIMessage(content="", tool_calls=[{
        "name": "draft_cold_email",
        "args": {"company_name": "SNSKIES", "company_info": "SNSKIES is a cybersecurity firm.", "service_offering": "AI"},
        "id": "draft_snskies",
    }]))
    send(ToolMessage(content="Hi SNSKIES team...", tool_call_id="draft_snskies"))

    send(AIMessage(content="", tool_calls=[{
        "name": "draft_cold_email",
        "args": {"company_name": "ActiveKey Solutions", "company_info": "ActiveKey Solutions provides software services.", "service_offering": "AI"},
        "id": "draft_activekey",
    }]))
    send(ToolMessage(content="Hi ActiveKey team...", tool_call_id="draft_activekey"))

    assert partial_results["SNSKIES"]["website"] == "https://snskies.com/"
    assert "enquiries@snskies.com" in partial_results["SNSKIES"]["email_info"]
    assert partial_results["ActiveKey Solutions"]["website"] == "https://activekeysolutions.com/"
    assert "info@activekeysolutions.com" in partial_results["ActiveKey Solutions"]["email_info"]
    print("PASS: batched parallel tool calls no longer cross-contaminate company website/email associations")


def test_partial_tracking_reports_not_found_rather_than_guessing_when_name_diverges_from_domain():
    """
    Confirms the honest precision-over-recall tradeoff: when a
    company's domain shares no text with its name or description (a
    real case seen in testing — "Liquid Technologies" using the
    domain "liqteq.com"), the website/email fields are reported as
    "Not found" rather than guessed, consistent with this project's
    approach elsewhere of never presenting an uncertain value as
    certain.
    """
    from langchain_core.messages import AIMessage, ToolMessage

    tool_call_registry = {}
    partial_results = {}
    tracking_state = {}

    def send(msg):
        track_partial_progress(msg, tool_call_registry, partial_results, tracking_state)

    send(AIMessage(content="", tool_calls=[{"name": "scrape_company_website", "args": {"url": "https://liqteq.com/"}, "id": "scrape_1"}]))
    send(ToolMessage(content="Company info: an AI solutions provider", tool_call_id="scrape_1"))
    send(AIMessage(content="", tool_calls=[{
        "name": "draft_cold_email",
        "args": {"company_name": "Liquid Technologies", "company_info": "Liquid Technologies is an enterprise AI solutions provider.", "service_offering": "AI"},
        "id": "draft_1",
    }]))
    send(ToolMessage(content="Hi Liquid Technologies team...", tool_call_id="draft_1"))

    assert partial_results["Liquid Technologies"]["website"] == "Not found"
    print("PASS: a domain that doesn't textually match the company name/description reports 'Not found', not a guess")


def test_format_partial_results_only_includes_critique_passed_companies():
    """Confirms a company that was drafted but never confirmed to pass critique is excluded from the formatted output — a half-finished result isn't safe to present as done."""
    partial_results = {
        "ReadyCo": {"company_name": "ReadyCo", "website": "https://readyco.com", "email_info": "info@readyco.com", "company_summary": "summary", "draft_email": "draft", "critique_passed": True},
        "UnfinishedCo": {"company_name": "UnfinishedCo", "website": "Not found", "email_info": "Not found", "company_summary": "summary", "draft_email": "draft"},
    }
    result = format_partial_results(partial_results)
    assert "ReadyCo" in result
    assert "UnfinishedCo" not in result
    print("PASS: only critique-passed companies appear in the formatted partial results")


def test_transient_503_shows_friendly_message_and_keeps_completed_work():
    """
    Regression test for the live crash: Gemini returned "503 UNAVAILABLE
    ... high demand" mid-run. That isn't a quota error, so it used to
    fall through to a raw traceback. It must now show a clear message,
    and any company already completed must still be shown and saved.
    """
    from unittest.mock import patch
    from langchain_core.messages import AIMessage, ToolMessage

    class FakeGraphHitting503:
        def stream(self, *args, **kwargs):
            yield {"messages": [AIMessage(content="", tool_calls=[{
                "name": "draft_cold_email",
                "args": {"company_name": "TestCo", "company_info": "TestCo builds AI.", "service_offering": "AI"},
                "id": "d1"}])]}
            yield {"messages": [ToolMessage(content="Hi TestCo team...", tool_call_id="d1")]}
            yield {"messages": [AIMessage(content="", tool_calls=[{
                "name": "critique_email",
                "args": {"company_name": "TestCo", "draft_email": "Hi TestCo team...", "company_info": "x"},
                "id": "c1"}])]}
            yield {"messages": [ToolMessage(content="PASSES: passes all checks", tool_call_id="c1")]}
            raise Exception("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand.', 'status': 'UNAVAILABLE'}}")

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    with patch("config.check_keys", return_value=[]):
        with patch("app.agent.build_agent", return_value=FakeGraphHitting503()):
            with patch("storage.save_session") as mock_save:
                at.text_area[0].set_value("Find AI startups in Lahore")
                at.button[0].click().run(timeout=15)

    assert not at.exception
    assert any("temporarily unreachable" in w.value.lower() for w in at.warning)
    assert not any("daily free-tier quota" in e.value.lower() for e in at.error)
    mock_save.assert_called_once()
    assert "TestCo" in mock_save.call_args.args[2]
    print("PASS: a transient 503 shows a clear message (not a raw crash) and keeps completed work")


def test_dropped_connection_shows_friendly_message_and_keeps_completed_work():
    """Regression test for the second live crash: httpx 'Server disconnected' mid-run must not be a raw traceback."""
    from unittest.mock import patch
    import httpx
    from langchain_core.messages import AIMessage, ToolMessage

    class FakeGraphDroppingConnection:
        def stream(self, *args, **kwargs):
            yield {"messages": [AIMessage(content="", tool_calls=[{
                "name": "draft_cold_email",
                "args": {"company_name": "TestCo", "company_info": "TestCo builds AI.", "service_offering": "AI"},
                "id": "d1"}])]}
            yield {"messages": [ToolMessage(content="Hi TestCo team...", tool_call_id="d1")]}
            yield {"messages": [AIMessage(content="", tool_calls=[{
                "name": "critique_email",
                "args": {"company_name": "TestCo", "draft_email": "Hi TestCo team...", "company_info": "x"},
                "id": "c1"}])]}
            yield {"messages": [ToolMessage(content="PASSES: passes all checks", tool_call_id="c1")]}
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    with patch("config.check_keys", return_value=[]):
        with patch("app.agent.build_agent", return_value=FakeGraphDroppingConnection()):
            with patch("storage.save_session") as mock_save:
                at.text_area[0].set_value("Find AI startups in Lahore")
                at.button[0].click().run(timeout=15)

    assert not at.exception
    assert any("temporarily unreachable" in w.value.lower() for w in at.warning)
    mock_save.assert_called_once()
    assert "TestCo" in mock_save.call_args.args[2]
    print("PASS: a dropped connection shows a clear message (not a raw crash) and keeps completed work")

def test_parallel_results_are_all_shown_and_organizer_output_wins():
    """
    Regression test for a live run: two lookups finished in one stream
    step and only the last was logged. Every result must appear, and the
    cards must use organize_results' output, not the model's retyped copy.
    """
    from unittest.mock import patch
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    organized = (
        "Company: OneCo\nWebsite: https://one.pk/\nEmail: a@one.pk (not verified, 79% confidence)\n"
        "Summary: Makes one.\nDraft email: Hi OneCo team,\n\nLine two.\n\n---\n\n"
        "Company: TwoCo\nWebsite: Not found\nEmail: b@two.pk (verified by Hunter.io, 97% confidence)\n"
        "Summary: Makes two.\nDraft email: Hi TwoCo team"
    )

    class FakeGraph:
        def stream(self, *args, **kwargs):
            messages = [HumanMessage(content="q")]
            batches = [
                [AIMessage(content="", tool_calls=[
                    {"name": "find_company_email", "args": {"domain": "one.pk"}, "id": "e1"},
                    {"name": "find_company_email", "args": {"domain": "two.pk"}, "id": "e2"}])],
                [ToolMessage(content="FIRSTRESULT", tool_call_id="e1"), ToolMessage(content="SECONDRESULT", tool_call_id="e2")],
                [AIMessage(content="", tool_calls=[{"name": "organize_results", "args": {"raw_results": "[]"}, "id": "o1"}])],
                [ToolMessage(content=organized, tool_call_id="o1")],
                [AIMessage(content="Company: RETYPED")],
            ]
            for batch in batches:
                messages = messages + batch
                yield {"messages": messages}

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    with patch("config.check_keys", return_value=[]):
        with patch("app.agent.build_agent", return_value=FakeGraph()):
            with patch("storage.save_session") as mock_save, patch("storage.get_all_sessions", return_value=[]):
                at.text_area[0].set_value("Find 2 companies")
                at.button[0].click().run(timeout=15)

    assert not at.exception
    shown = "\n".join(m.value for m in at.markdown)
    assert shown.count("FIRSTRESULT") == 1 and shown.count("SECONDRESULT") == 1
    assert "OneCo" in shown and "TwoCo" in shown and "RETYPED" not in shown
    assert at.code[0].value == "Hi OneCo team,\n\nLine two."
    assert mock_save.call_args.args[2] == organized
    print("PASS: every parallel result is logged and cards use the organizer's own output")


def test_partial_result_uses_the_drafts_own_recipient():
    """An interrupted run reports the address the draft was written for."""
    from langchain_core.messages import AIMessage, ToolMessage
    registry, partial, state = {}, {}, {}
    call = {"name": "draft_cold_email", "id": "d", "args": {
        "company_name": "Liquid Technologies", "company_info": "AI", "recipient_email": "info@liqteq.com"}}
    track_partial_progress(AIMessage(content="", tool_calls=[call]), registry, partial, state)
    track_partial_progress(ToolMessage(content="Hi", tool_call_id="d"), registry, partial, state)
    assert partial["Liquid Technologies"]["email_info"] == "info@liqteq.com (not verified)"
    print("PASS: an interrupted run reports the draft's own recipient")

def test_scraped_text_cannot_inject_markdown():
    """Page text must show as written: no images, links or icons rendered from it."""
    from app.streamlit_app import _plain
    assert _plain("![x](http://e.pk)\n:red[a]") == r"\!\[x\]\(http\://e.pk\) \:red\[a\]"
    print("PASS: Markdown in scraped text is escaped")


if __name__ == "__main__":
    test_scraped_text_cannot_inject_markdown()
    test_parallel_results_are_all_shown_and_organizer_output_wins()
    test_partial_result_uses_the_drafts_own_recipient()
    test_app_runs_without_crashing()
    test_title_and_inputs_render()
    test_missing_key_warning_shown()
    test_run_blocked_with_missing_keys()
    test_empty_query_shows_error_when_keys_present()
    test_history_tab_shows_no_runs_message_when_empty()
    test_history_tab_displays_persisted_sessions()
    test_tabs_render()
    test_evaluation_tab_shows_empty_state()
    test_evaluation_tab_shows_metrics_when_results_exist()
    test_evaluation_tab_warns_about_stale_prompt_version_results()
    test_recursion_limit_error_shows_clear_warning_not_a_crash()
    test_quota_error_mid_run_shows_clear_message_not_a_crash()
    test_completed_company_is_saved_when_quota_interrupts_the_run()
    test_partial_tracking_correctly_associates_companies_under_batched_parallel_calls()
    test_partial_tracking_reports_not_found_rather_than_guessing_when_name_diverges_from_domain()
    test_format_partial_results_only_includes_critique_passed_companies()
    test_transient_503_shows_friendly_message_and_keeps_completed_work()
    test_dropped_connection_shows_friendly_message_and_keeps_completed_work()
    print("\nAll tests passed.")
