"""
Evaluation runner.

Runs the fixed query set in evaluation/queries.py against the real
agent and logs a structured result per query to results.jsonl.

Designed around a real constraint: Gemini's free tier allows 20
requests/day, and a single agent run can use several Gemini calls (one
per reasoning step). Running all 16 queries in one sitting is not
realistic on the free tier. So this script is resumable — it skips
any query id already present in results.jsonl — and stops cleanly the
moment it detects a quota-exhaustion error, rather than burning through
the remaining queries logging them all as false "failures." Run it
again after the quota resets (or on a later day) to pick up where it
left off.

Every result is also tagged with the system prompt's version hash
(app.agent.PROMPT_VERSION) at the time it ran — so if the prompt
changes later, evaluation/summarize.py can tell old results apart
from current ones instead of silently averaging them together.

Usage:
    python evaluation/run_eval.py
"""
import sys
import os
import json
import re
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.queries import QUERIES, validate_queries
from app.agent import build_agent, RECURSION_LIMIT, extract_text, PROMPT_VERSION
from retry_utils import is_quota_error, is_transient_error  # noqa: F401 — is_quota_error re-exported so existing imports keep working

RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")


def should_pause_run(exc: Exception) -> bool:
    """
    True when a failure is the provider's problem, not the agent's — a
    rate limit/quota, or a transient server/network error (a 503
    "high demand" overload, a dropped connection). These must pause the batch (to be retried on the
    next run) rather than be recorded as agent failures: logging a
    Google outage as a failed query would corrupt the error-rate metric
    this harness exists to measure honestly.
    """
    return is_quota_error(exc) or is_transient_error(exc)


def load_completed_ids(results_path: str = RESULTS_PATH) -> set[str]:
    """
    Returns the set of query ids already present in the results file,
    so a re-run skips them instead of re-spending API quota on
    queries that already have a recorded result.
    """
    if not os.path.exists(results_path):
        return set()
    completed = set()
    with open(results_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                completed.add(record["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return completed


def append_result(record: dict, results_path: str = RESULTS_PATH) -> None:
    """Appends one result record as a JSON line, flushing immediately so partial progress survives a crash or quota stop."""
    with open(results_path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def count_outcomes(messages: list) -> dict:
    """
    Counts what a run actually delivered, from the tools' own results:
    companies in the last successful organize_results output, and how many
    draft reviews ended in a rejection. Reaching the final step alone
    says nothing about whether the requested companies were found.
    """
    results = [(getattr(m, "name", None), str(m.content)) for m in messages if type(m).__name__ == "ToolMessage"]
    organized = [c for name, c in results if name == "organize_results" and c.startswith("Company:")]
    reviews = [c for name, c in results if name == "critique_email"]
    return {
        "companies_delivered": len(re.findall(r"^Company:", organized[-1], re.MULTILINE)) if organized else 0,
        "drafts_reviewed": len(reviews),
        "drafts_rejected": sum(c.startswith("NEEDS REVISION") for c in reviews),
        "reviews_failed": sum("critique call failed" in c for c in reviews),
    }


def run_one_query(query_entry: dict) -> dict:
    """
    Runs a single query through the real agent and returns a
    structured result record. Tracks which tools were called (to
    verify organize_results was reached — the signal that the agent
    completed its structured workflow rather than giving up early)
    and total latency.
    """
    graph = build_agent()
    tool_calls_seen = []
    final_output = ""
    messages = []

    full_input = f"{query_entry['query']}. Offering: {query_entry['offering']}"
    start = time.time()

    for step in graph.stream(
        {"messages": [{"role": "user", "content": full_input}]},
        config={"recursion_limit": RECURSION_LIMIT},
        # Without this, each step arrives keyed by graph node, "messages" is
        # never found, and every run is recorded as incomplete.
        stream_mode="values",
    ):
        messages = step.get("messages", [])
        if not messages:
            continue
        last_message = messages[-1]
        tool_calls = getattr(last_message, "tool_calls", None)
        if tool_calls:
            tool_calls_seen.extend(tc["name"] for tc in tool_calls)
        content = getattr(last_message, "content", None)
        if content and not tool_calls and type(last_message).__name__ == "AIMessage":
            final_output = extract_text(content)

    latency = round(time.time() - start, 1)
    organize_results_called = "organize_results" in tool_calls_seen

    return {
        "id": query_entry["id"],
        "category": query_entry["category"],
        "query": query_entry["query"],
        "offering": query_entry["offering"],
        "success": True,
        "error": None,
        "latency_seconds": latency,
        "tool_call_count": len(tool_calls_seen),
        "tools_used": sorted(set(tool_calls_seen)),
        "organize_results_called": organize_results_called,
        **count_outcomes(messages),
        "final_output_preview": final_output[:800],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt_version": PROMPT_VERSION,
    }


def main():
    # A console that can't show a symbol must not turn a finished run into a failure.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    errors = validate_queries(QUERIES)
    if errors:
        print("Query set validation failed:")
        for e in errors:
            print(f"  - {e}")
        return

    completed_ids = load_completed_ids()
    remaining = [q for q in QUERIES if q["id"] not in completed_ids]

    print(f"{len(completed_ids)}/{len(QUERIES)} queries already have results.")
    if not remaining:
        print("All queries complete. Run evaluation/summarize.py to see the report.")
        return
    print(f"Running {len(remaining)} remaining queries...\n")

    for query_entry in remaining:
        print(f"[{query_entry['id']}] {query_entry['query']}")
        try:
            record = run_one_query(query_entry)
            append_result(record)
            status = "✓ completed" if record["organize_results_called"] else "⚠ did not reach organize_results"
            print(f"  {status} — {record['latency_seconds']}s, {record['tool_call_count']} tool calls\n")
        except Exception as e:
            if should_pause_run(e):
                print(f"\nAPI quota exhausted or Gemini temporarily unavailable: {e}")
                print("Stopping here — this query was NOT recorded as a failure, so it will be retried next run.")
                print("Run this script again later (quota resets ~24h; an overload usually clears in minutes) to continue.")
                break
            else:
                record = {
                    "id": query_entry["id"],
                    "category": query_entry["category"],
                    "query": query_entry["query"],
                    "offering": query_entry["offering"],
                    "success": False,
                    "error": str(e)[:500],
                    "latency_seconds": None,
                    "tool_call_count": None,
                    "tools_used": [],
                    "organize_results_called": False,
                    "final_output_preview": "",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "prompt_version": PROMPT_VERSION,
                }
                append_result(record)
                print(f"  ✗ failed — {e}\n")

    print(f"\nResults saved to {RESULTS_PATH}")
    print("Run evaluation/summarize.py to see the current report.")


if __name__ == "__main__":
    main()
