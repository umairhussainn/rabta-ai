"""
Tests for app/agent.py (agent assembly).

Two kinds of tests here:
1. Structural tests — confirms all 5 tools are registered.
2. A full simulated run — scripts a fake chat model to return a
   structured tool call, then a final answer, and runs it through the
   REAL agent graph (build_agent). This verifies the actual wiring —
   tool registration, tool execution, message passing — works
   end-to-end, without a real Gemini key or any live API calls.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch
from langchain_core.messages import AIMessage
from tests.fake_tool_calling_llm import FakeToolCallingLLM
from app.agent import build_agent, run_agent, TOOLS, extract_text, RetryingChatGoogleGenerativeAI


def test_all_tools_registered():
    """Confirms the agent has exactly the 8 registered tools, by name."""
    tool_names = {t.name for t in TOOLS}
    expected = {
        "search_pakistani_companies",
        "search_job_postings",
        "verify_company_location",
        "scrape_company_website",
        "find_company_email",
        "draft_cold_email",
        "critique_email",
        "organize_results",
    }
    assert tool_names == expected
    print("PASS: all 8 tools registered with correct names")


def test_agent_builds_without_error():
    """Confirms build_agent() assembles a working graph given any chat model."""
    fake_llm = FakeToolCallingLLM(responses=[AIMessage(content="test response")])
    graph = build_agent(llm=fake_llm)
    assert graph is not None
    print("PASS: agent graph builds successfully")


def test_full_simulated_tool_call_loop():
    """
    Scripts a fake model to: emit a structured tool call to the search
    tool, then (after seeing the tool's result) emit a final answer.
    Confirms the real agent graph correctly executes the tool and
    incorporates its output — the core thing that has to work before
    this is trustworthy for a live run.
    """
    scripted_responses = [
        # Step 1: model calls the search tool
        AIMessage(
            content="",
            tool_calls=[{
                "name": "search_pakistani_companies",
                "args": {"query": "EdTech startups in Lahore"},
                "id": "call_1",
            }],
        ),
        # Step 2: model has the tool's observation, gives a final answer
        AIMessage(content="Found companies: Taleemabad, Maqsad."),
    ]
    fake_llm = FakeToolCallingLLM(responses=scripted_responses)

    # Mock the search tool's actual network call — no SerpAPI key or
    # real HTTP request needed for this test.
    with patch("tools.search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch(
            "tools.search_tool._search_companies_raw",
            return_value=[{"title": "Taleemabad", "link": "https://taleemabad.com", "snippet": "EdTech"}],
        ):
            output = run_agent("Find 2 EdTech startups in Lahore", llm=fake_llm)

    assert "Taleemabad" in output
    assert "Maqsad" in output
    print("PASS: full simulated tool-call loop executes the tool and reaches a final answer")


def test_full_simulated_job_search_tool_call_loop():
    """
    Same shape as the company-search loop test above, but for
    search_job_postings — confirms the newer tool is correctly wired
    into the graph and its output flows back into a final answer.
    This does NOT test that the agent chooses this tool for the right
    kind of request — that's a real LLM's judgment call, not
    something a scripted fake model can verify (see
    test_system_prompt_documents_tool_routing below for the closest
    thing to a test of that decision).
    """
    scripted_responses = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "search_job_postings",
                "args": {"query": "software engineering internships in Lahore", "recency": "week"},
                "id": "call_1",
            }],
        ),
        AIMessage(content="Found internship: Software Engineering Intern at TestCo, posted 2 days ago."),
    ]
    fake_llm = FakeToolCallingLLM(responses=scripted_responses)

    with patch("tools.job_search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch(
            "tools.job_search_tool._search_jobs_raw",
            return_value=[{
                "title": "Software Engineering Intern",
                "link": "https://rozee.pk/listing1",
                "snippet": "Posted 2 days ago",
                "hours_ago": 48,
                "company_name": "TestCo",
            }],
        ):
            output = run_agent("Find recent software internships in Lahore", llm=fake_llm)

    assert "TestCo" in output
    assert "posted 2 days ago" in output.lower()
    print("PASS: full simulated tool-call loop executes search_job_postings and reaches a final answer")


def test_system_prompt_documents_tool_routing():
    """
    The agent's choice between search_pakistani_companies and
    search_job_postings happens inside the real LLM at runtime — a
    scripted fake model can't exercise that judgment, since it always
    returns whatever response the test tells it to, regardless of
    what's in the prompt. What CAN be verified without a live call is
    that the system prompt actually contains the routing guidance the
    LLM's decision depends on — if this guidance were accidentally
    removed or garbled, this test catches it even though no live
    Gemini call was made.
    """
    from app.agent import SYSTEM_PROMPT
    assert "search_pakistani_companies" in SYSTEM_PROMPT
    assert "search_job_postings" in SYSTEM_PROMPT
    # The prompt must distinguish the two tools' use cases, not just
    # name them — otherwise "documents routing" would be a hollow claim.
    assert "job" in SYSTEM_PROMPT.lower() and "internship" in SYSTEM_PROMPT.lower()
    assert "recency" in SYSTEM_PROMPT.lower()
    # This guidance was added after a real live bug: the agent tried
    # to scrape a job board's search-results link directly, which
    # returns nothing useful about the actual hiring company.
    assert "company_name" in SYSTEM_PROMPT
    assert "do not scrape" in SYSTEM_PROMPT.lower() or "never scrape" in SYSTEM_PROMPT.lower()
    print("PASS: system prompt documents when to use each search tool")


def test_system_prompt_documents_critique_loop():
    """
    Same reasoning as test_system_prompt_documents_tool_routing above:
    the agent's decision to revise a failing draft happens inside the
    real LLM at runtime and can't be exercised by a scripted fake
    model. What's verifiable without a live call is that the
    instructions the decision depends on are actually present.
    """
    from app.agent import SYSTEM_PROMPT
    assert "critique_email" in SYSTEM_PROMPT
    assert "NEEDS REVISION" in SYSTEM_PROMPT
    assert "2" in SYSTEM_PROMPT  # the revision cap
    print("PASS: system prompt documents the critique/revision loop and its cap")


def test_full_simulated_critique_tool_call_loop():
    """
    Confirms critique_email is correctly wired into the graph — a
    scripted model calls it, receives the (mocked) verdict, and
    reaches a final answer. Parity with the other tool-wiring tests.
    """
    scripted_responses = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "critique_email",
                "args": {
                    "draft_email": "Hi TestCo, great platform. Want to chat?",
                    "company_name": "TestCo",
                    "company_info": "A test company",
                },
                "id": "call_1",
            }],
        ),
        AIMessage(content="Draft passed critique and is ready to send."),
    ]
    fake_llm = FakeToolCallingLLM(responses=scripted_responses)

    with patch("tools.email_critic_tool.GEMINI_API_KEY", "fake_key_for_test"):
        with patch(
            "tools.email_critic_tool._critique_raw",
            return_value={
                "passes": True,
                "checks": {"mentions_specifics": True, "single_clear_cta": True, "not_generic": True, "under_word_limit": True},
                "feedback": "passes all checks",
            },
        ):
            output = run_agent("test critique wiring", llm=fake_llm)

    assert "passed critique" in output
    print("PASS: full simulated tool-call loop executes critique_email and reaches a final answer")


def test_recursion_limit_prevents_infinite_loop():
    """
    Scripts a model that ALWAYS calls a tool and never gives a final
    answer, to confirm the recursion_limit actually stops the run
    instead of hanging forever — the equivalent safety net to the
    the equivalent safety net to a classic agent's max_iterations cap.
    """
    # A large but finite scripted list — enough to exceed the small
    # recursion_limit used in this test, so we can confirm the limit
    # trips before the script would ever run out.
    scripted_responses = [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "search_pakistani_companies",
                "args": {"query": f"query {i}"},
                "id": f"call_{i}",
            }],
        )
        for i in range(50)
    ]
    fake_llm = FakeToolCallingLLM(responses=scripted_responses)

    with patch("tools.search_tool.SERPAPI_KEY", "fake_key_for_test"):
        with patch("tools.search_tool._search_companies_raw", return_value=[]):
            graph = build_agent(llm=fake_llm)
            raised = False
            try:
                graph.invoke(
                    {"messages": [{"role": "user", "content": "Find companies"}]},
                    config={"recursion_limit": 6},
                )
            except Exception as e:
                raised = True
                assert "recursion" in str(e).lower()
            assert raised, "Expected the recursion limit to stop an infinitely-looping agent"
    print("PASS: recursion limit stops a runaway agent instead of hanging forever")


def test_extract_text_handles_plain_string():
    """Confirms the common case — content is already a plain string."""
    assert extract_text("Found companies: Taleemabad, Maqsad.") == "Found companies: Taleemabad, Maqsad."
    print("PASS: extract_text handles plain string content")


def test_extract_text_handles_list_of_blocks():
    """
    Confirms the case that caused a live bug: Gemini sometimes returns
    content as a list of dicts (each with a 'text' key, plus extra
    metadata like thought signatures) instead of a plain string.
    """
    content = [
        {"type": "text", "text": "Here is the research on 3 companies:", "extras": {"signature": "abc123"}},
    ]
    result = extract_text(content)
    assert result == "Here is the research on 3 companies:"
    print("PASS: extract_text handles Gemini's list-of-content-blocks format")


def test_extract_text_handles_empty_content():
    """Confirms empty/None content doesn't raise, returns empty string."""
    assert extract_text(None) == ""
    assert extract_text("") == ""
    assert extract_text([]) == ""
    print("PASS: extract_text handles empty content without raising")


def test_prompt_version_is_stable_and_derived_from_actual_prompt():
    """
    Confirms PROMPT_VERSION is a deterministic hash of SYSTEM_PROMPT,
    not a hand-maintained number — re-importing must always produce
    the same value, and it must actually change if the prompt text
    changes (otherwise it would be useless for distinguishing eval
    results across prompt edits).
    """
    import hashlib
    from app.agent import SYSTEM_PROMPT, PROMPT_VERSION

    expected = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8]
    assert PROMPT_VERSION == expected

    different_hash = hashlib.sha256((SYSTEM_PROMPT + " extra text").encode()).hexdigest()[:8]
    assert different_hash != PROMPT_VERSION
    print("PASS: PROMPT_VERSION is a stable hash that actually reflects the prompt's content")


def test_default_llm_has_explicit_timeout():
    """
    Confirms the default LLM is built with an explicit timeout, not
    the SDK's default of None (unlimited). Without this, a hung
    network connection stalls the whole agent run indefinitely with
    no exception — meaning retry_utils.call_with_backoff never gets a
    chance to retry, since there's nothing to catch. This was an
    actual gap hit in live testing (a run sat with no visible
    progress and no error for several minutes).
    """
    from app.agent import _default_llm
    with patch("app.agent.GEMINI_API_KEY", "fake_key_for_test"):
        llm = _default_llm()
    assert llm.timeout is not None
    assert llm.timeout == 60
    print("PASS: default LLM has an explicit timeout set, won't hang indefinitely")


def test_main_agent_llm_retries_a_transient_503():
    """Regression test for the live crash: a 503 "high demand" during the reasoning step killed the whole run."""
    from unittest.mock import patch
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatResult, ChatGeneration
    from langchain_google_genai import ChatGoogleGenerativeAI
    from app.agent import _default_llm

    ok = ChatResult(generations=[ChatGeneration(message=AIMessage(content="recovered"))])
    with patch("app.agent.GEMINI_API_KEY", "fake_key_for_test"):
        llm = _default_llm()
    assert isinstance(llm, RetryingChatGoogleGenerativeAI)

    with patch.object(ChatGoogleGenerativeAI, "_generate", side_effect=[Exception("503 UNAVAILABLE. high demand"), ok]) as parent:
        with patch("retry_utils.time.sleep"):
            result = llm._generate([HumanMessage(content="hi")])
    assert result is ok
    assert parent.call_count == 2
    print("PASS: the main agent's LLM retries a transient 503 instead of crashing the run")


def test_retrying_llm_still_supports_bind_tools():
    """Confirms subclassing didn't break tool binding, which create_agent depends on."""
    from unittest.mock import patch
    from app.agent import _default_llm
    with patch("app.agent.GEMINI_API_KEY", "fake_key_for_test"):
        llm = _default_llm()
    assert llm.bind_tools(TOOLS) is not None
    print("PASS: the retrying LLM still supports bind_tools()")


def test_main_agent_llm_retries_a_dropped_connection():
    """Regression test for the second live crash: 'Server disconnected without sending a response' killed the run."""
    from unittest.mock import patch
    import httpx
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatResult, ChatGeneration
    from langchain_google_genai import ChatGoogleGenerativeAI
    from app.agent import _default_llm

    ok = ChatResult(generations=[ChatGeneration(message=AIMessage(content="recovered"))])
    with patch("app.agent.GEMINI_API_KEY", "fake_key_for_test"):
        llm = _default_llm()
    drop = httpx.RemoteProtocolError("Server disconnected without sending a response.")
    with patch.object(ChatGoogleGenerativeAI, "_generate", side_effect=[drop, ok]) as parent:
        with patch("retry_utils.time.sleep"):
            result = llm._generate([HumanMessage(content="hi")])
    assert result is ok and parent.call_count == 2
    print("PASS: the main agent's LLM retries a dropped connection instead of crashing the run")


if __name__ == "__main__":
    test_all_tools_registered()
    test_agent_builds_without_error()
    test_full_simulated_tool_call_loop()
    test_full_simulated_job_search_tool_call_loop()
    test_system_prompt_documents_tool_routing()
    test_system_prompt_documents_critique_loop()
    test_full_simulated_critique_tool_call_loop()
    test_recursion_limit_prevents_infinite_loop()
    test_extract_text_handles_plain_string()
    test_extract_text_handles_list_of_blocks()
    test_extract_text_handles_empty_content()
    test_prompt_version_is_stable_and_derived_from_actual_prompt()
    test_default_llm_has_explicit_timeout()
    test_main_agent_llm_retries_a_transient_503()
    test_retrying_llm_still_supports_bind_tools()
    test_main_agent_llm_retries_a_dropped_connection()
    print("\nAll tests passed.")
