"""
Tests for the evaluation harness (evaluation/queries.py,
evaluation/run_eval.py, evaluation/summarize.py).

run_eval.py's actual agent-calling loop isn't unit-tested here — it
requires a live Gemini/SerpAPI key by design, and this project's test
philosophy is to never spend real API quota in the test suite. What
IS tested: the query set's structural correctness, the
resumability/quota-detection logic, and all metric computation — pure
functions with no I/O, fully testable offline.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import tempfile
from evaluation.queries import QUERIES, validate_queries
from evaluation.run_eval import is_quota_error, load_completed_ids, append_result, should_pause_run
from evaluation.summarize import (
    compute_metrics,
    format_markdown_table,
    write_manual_scoring_template,
    count_excluded_by_version,
)


def test_query_set_is_well_formed():
    """Confirms the actual shipped query set passes its own validator — catches a broken query set before it burns API quota."""
    errors = validate_queries(QUERIES)
    assert errors == []
    print("PASS: the shipped query set is well-formed (no duplicates, all required fields present)")


def test_query_set_covers_both_categories():
    """Confirms the query set actually exercises both search tools, not just one."""
    categories = {q["category"] for q in QUERIES}
    assert categories == {"company", "job"}
    company_count = sum(1 for q in QUERIES if q["category"] == "company")
    job_count = sum(1 for q in QUERIES if q["category"] == "job")
    assert company_count >= 5
    assert job_count >= 5
    print(f"PASS: query set covers both categories ({company_count} company, {job_count} job)")


def test_validate_queries_catches_duplicate_ids():
    """Confirms the validator actually catches a broken query set, not just passes anything."""
    bad_queries = [
        {"id": "dup", "category": "company", "query": "test", "offering": "test"},
        {"id": "dup", "category": "job", "query": "test2", "offering": "test2"},
    ]
    errors = validate_queries(bad_queries)
    assert any("Duplicate query id" in e for e in errors)
    print("PASS: validator catches duplicate query ids")


def test_validate_queries_catches_invalid_category():
    """Confirms the validator catches a category outside {company, job}."""
    bad_queries = [{"id": "x", "category": "invalid_category", "query": "test", "offering": "test"}]
    errors = validate_queries(bad_queries)
    assert any("invalid category" in e.lower() for e in errors)
    print("PASS: validator catches an invalid category")


def test_is_quota_error_detects_rate_limit_messages():
    """Confirms quota/rate-limit errors are correctly distinguished from other failures."""
    assert is_quota_error(Exception("429 RESOURCE_EXHAUSTED: quota exceeded")) is True
    assert is_quota_error(Exception("Rate limit exceeded, please retry")) is True
    assert is_quota_error(Exception("Connection timed out")) is False
    assert is_quota_error(Exception("models/gemini-flash-latest is not found")) is False
    print("PASS: quota errors correctly distinguished from other failure types")


def test_load_completed_ids_enables_resumability():
    """Confirms a previous run's results are correctly read back as 'already done', so a re-run skips them."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"id": "company_01", "success": True}) + "\n")
        f.write(json.dumps({"id": "job_01", "success": False}) + "\n")
        path = f.name

    completed = load_completed_ids(path)
    assert completed == {"company_01", "job_01"}
    os.remove(path)
    print("PASS: previously-completed query ids are correctly loaded for resumability")


def test_load_completed_ids_handles_missing_file():
    """Confirms a first-ever run (no results file yet) doesn't crash, just returns empty."""
    assert load_completed_ids("/tmp/definitely_does_not_exist_xyz.jsonl") == set()
    print("PASS: missing results file handled cleanly, returns empty set")


def test_append_result_is_resumable_across_calls():
    """Confirms appended results accumulate correctly across multiple calls, simulating a multi-day run."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        path = f.name
    os.remove(path)  # start with no file, let append_result create it

    append_result({"id": "q1", "success": True}, path)
    append_result({"id": "q2", "success": False}, path)

    completed = load_completed_ids(path)
    assert completed == {"q1", "q2"}
    os.remove(path)
    print("PASS: results accumulate correctly across multiple append calls")


def test_compute_metrics_on_empty_results():
    """Confirms metrics computation handles the zero-results case without dividing by zero."""
    metrics = compute_metrics([])
    assert metrics["total_queries"] == 0
    assert metrics["completion_rate_pct"] is None
    print("PASS: empty results handled without a division-by-zero error")


def test_compute_metrics_calculates_correct_rates():
    """Confirms completion rate, error rate, and averages are calculated correctly against known input."""
    records = [
        {"success": True, "organize_results_called": True, "latency_seconds": 10.0, "tool_call_count": 4},
        {"success": True, "organize_results_called": True, "latency_seconds": 20.0, "tool_call_count": 6},
        {"success": True, "organize_results_called": False, "latency_seconds": 5.0, "tool_call_count": 2},
        {"success": False, "organize_results_called": False, "latency_seconds": None, "tool_call_count": None},
    ]
    metrics = compute_metrics(records)
    assert metrics["total_queries"] == 4
    assert metrics["completion_rate_pct"] == 50.0  # 2 of 4 reached organize_results
    assert metrics["error_rate_pct"] == 25.0  # 1 of 4 failed
    assert metrics["avg_latency_seconds"] == 11.7  # avg of 10, 20, 5
    assert metrics["avg_tool_calls"] == 4.0  # avg of 4, 6, 2
    print("PASS: completion rate, error rate, and averages calculated correctly")


def test_format_markdown_table_handles_no_results():
    """Confirms the table formatter gives a clear instruction instead of a blank/broken table when nothing's run yet."""
    table = format_markdown_table(compute_metrics([]))
    assert "run_eval.py" in table
    print("PASS: markdown table gives a clear next step when no results exist yet")


def test_format_markdown_table_renders_real_metrics():
    """Confirms a populated metrics dict renders as an actual markdown table."""
    metrics = compute_metrics([
        {"success": True, "organize_results_called": True, "latency_seconds": 15.0, "tool_call_count": 5},
    ])
    table = format_markdown_table(metrics)
    assert "| Metric | Result |" in table
    assert "100.0%" in table  # completion rate
    print("PASS: markdown table renders real computed metrics")


def test_manual_scoring_template_only_includes_completed_queries():
    """Confirms the manual review template only lists queries that actually reached organize_results, not failures."""
    records = [
        {"id": "q1", "query": "test1", "final_output_preview": "output1", "organize_results_called": True},
        {"id": "q2", "query": "test2", "final_output_preview": "output2", "organize_results_called": False},
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        path = f.name

    count = write_manual_scoring_template(records, path)
    assert count == 1

    with open(path) as f:
        content = f.read()
    assert "q1" in content
    assert "q2" not in content
    os.remove(path)
    print("PASS: manual scoring template only includes queries that actually completed")


def test_compute_metrics_without_filter_includes_all_versions():
    """Confirms the default (no filter) behavior is unchanged — backward compatible with existing callers."""
    records = [
        {"success": True, "organize_results_called": True, "latency_seconds": 10.0, "tool_call_count": 4, "prompt_version": "aaa11111"},
        {"success": True, "organize_results_called": True, "latency_seconds": 20.0, "tool_call_count": 6, "prompt_version": "bbb22222"},
    ]
    metrics = compute_metrics(records)
    assert metrics["total_queries"] == 2
    print("PASS: compute_metrics with no filter includes records from every prompt version")


def test_compute_metrics_filters_to_matching_version_only():
    """Confirms filter_version excludes records from a different prompt version, not just labels them."""
    records = [
        {"success": True, "organize_results_called": True, "latency_seconds": 10.0, "tool_call_count": 4, "prompt_version": "current1"},
        {"success": True, "organize_results_called": True, "latency_seconds": 999.0, "tool_call_count": 99, "prompt_version": "stale0001"},
    ]
    metrics = compute_metrics(records, filter_version="current1")
    assert metrics["total_queries"] == 1
    assert metrics["avg_latency_seconds"] == 10.0  # the stale-version record's 999.0 must not pollute this average
    print("PASS: filtering by prompt version excludes stale-version records from the computed metrics")


def test_compute_metrics_filters_out_records_with_no_version_tag():
    """Confirms records from before prompt versioning existed (no prompt_version field) are excluded when filtering, not silently included."""
    records = [
        {"success": True, "organize_results_called": True, "latency_seconds": 10.0, "tool_call_count": 4, "prompt_version": "current1"},
        {"success": True, "organize_results_called": True, "latency_seconds": 5.0, "tool_call_count": 2},  # no prompt_version at all
    ]
    metrics = compute_metrics(records, filter_version="current1")
    assert metrics["total_queries"] == 1
    print("PASS: records with no prompt_version tag are excluded when filtering by a specific version")


def test_count_excluded_by_version_counts_correctly():
    """Confirms the exclusion counter correctly counts records NOT matching the current version, including untagged ones."""
    records = [
        {"prompt_version": "current1"},
        {"prompt_version": "current1"},
        {"prompt_version": "stale0001"},
        {},  # untagged, from before versioning existed
    ]
    assert count_excluded_by_version(records, "current1") == 2
    print("PASS: exclusion counter correctly counts stale and untagged records")


def test_count_excluded_by_version_is_zero_when_all_match():
    """Confirms a fully up-to-date results file reports zero exclusions."""
    records = [{"prompt_version": "current1"}, {"prompt_version": "current1"}]
    assert count_excluded_by_version(records, "current1") == 0
    print("PASS: exclusion counter is zero when every record matches the current version")


def test_should_pause_run_treats_provider_outages_as_pauses_not_agent_failures():
    """A 503 overload or quota error must pause the batch, never be logged as an agent failure."""
    assert should_pause_run(Exception("503 UNAVAILABLE. high demand")) is True
    assert should_pause_run(Exception("429 RESOURCE_EXHAUSTED quota")) is True
    import httpx
    assert should_pause_run(httpx.RemoteProtocolError("Server disconnected")) is True
    assert should_pause_run(Exception("KeyError: 'company_name'")) is False
    print("PASS: provider outages pause the evaluation run instead of counting as agent failures")

def test_run_one_query_counts_tools_and_completion():
    """
    Runs the real agent graph with a scripted LLM. Regression test: the
    runner once read the stream in the wrong format and recorded zero
    tool calls and "incomplete" for every run.
    """
    from unittest.mock import patch
    from langchain_core.messages import AIMessage
    from app.agent import build_agent
    from evaluation import run_eval
    from tests.fake_tool_calling_llm import FakeToolCallingLLM

    entry = {"company_name": "TestCo"}
    llm = FakeToolCallingLLM(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "organize_results", "args": {"raw_results": json.dumps([entry])}, "id": "1"},
            {"name": "organize_results", "args": {"raw_results": json.dumps([entry])}, "id": "2"},
        ]),
        AIMessage(content="Final answer"),
    ])
    with patch.object(run_eval, "build_agent", lambda: build_agent(llm=llm)):
        record = run_eval.run_one_query(QUERIES[0])
    assert record["tool_call_count"] == 2
    assert record["organize_results_called"] is True
    assert record["final_output_preview"] == "Final answer"
    assert record["companies_delivered"] == 1
    assert record["drafts_reviewed"] == 0
    print("PASS: the evaluation runner counts tool calls and detects completion")


if __name__ == "__main__":
    test_run_one_query_counts_tools_and_completion()
    test_query_set_is_well_formed()
    test_query_set_covers_both_categories()
    test_validate_queries_catches_duplicate_ids()
    test_validate_queries_catches_invalid_category()
    test_is_quota_error_detects_rate_limit_messages()
    test_load_completed_ids_enables_resumability()
    test_load_completed_ids_handles_missing_file()
    test_append_result_is_resumable_across_calls()
    test_compute_metrics_on_empty_results()
    test_compute_metrics_calculates_correct_rates()
    test_format_markdown_table_handles_no_results()
    test_format_markdown_table_renders_real_metrics()
    test_manual_scoring_template_only_includes_completed_queries()
    test_compute_metrics_without_filter_includes_all_versions()
    test_compute_metrics_filters_to_matching_version_only()
    test_compute_metrics_filters_out_records_with_no_version_tag()
    test_count_excluded_by_version_counts_correctly()
    test_count_excluded_by_version_is_zero_when_all_match()
    test_should_pause_run_treats_provider_outages_as_pauses_not_agent_failures()
    print("\nAll tests passed.")
