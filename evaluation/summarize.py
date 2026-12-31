"""
Evaluation summarizer.

Reads results.jsonl and computes the metrics that go in the README's
evaluation table: task completion rate, average tool calls, average
latency, and error rate. All computed from the recorded run data —
nothing here is estimated or guessed.

One metric — personalization quality — is deliberately NOT
auto-scored here. Scoring "is this email actually personalized"
accurately would require either a human reading each draft, or
another LLM call to judge it (which spends more of the same limited
API quota this whole harness is designed to conserve). Auto-scoring
it with a cheap heuristic (e.g. "does it mention the company name")
would produce a number that looks precise but measures very little —
worse than being upfront that this one is a manual step. This script
instead exports a template for a quick manual pass.

Usage:
    python evaluation/summarize.py
"""
import sys
import os
import json
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")
MANUAL_TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manual_scores_template.csv")


def load_results(results_path: str = RESULTS_PATH) -> list[dict]:
    """Reads all result records from the JSONL file. Returns an empty list if the file doesn't exist yet."""
    if not os.path.exists(results_path):
        return []
    records = []
    with open(results_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def compute_metrics(records: list[dict], filter_version: str | None = None) -> dict:
    """
    Computes summary metrics from a list of result records. Pure
    function, no I/O — this is what's directly unit-tested, since
    run_eval.py's live agent calls can't be tested without a real key.

    If filter_version is given, only records tagged with that exact
    prompt_version are included — records from a different (or
    missing/older) prompt version are silently excluded from the
    metrics rather than averaged in, since they measured a different
    agent. Pass None (the default) to include everything unfiltered.
    """
    if filter_version is not None:
        records = [r for r in records if r.get("prompt_version") == filter_version]

    total = len(records)
    if total == 0:
        return {
            "total_queries": 0,
            "completion_rate_pct": None,
            "error_rate_pct": None,
            "avg_latency_seconds": None,
            "avg_tool_calls": None,
        }

    successes = [r for r in records if r.get("success")]
    completed = [r for r in records if r.get("organize_results_called")]
    failures = [r for r in records if not r.get("success")]

    latencies = [r["latency_seconds"] for r in successes if r.get("latency_seconds") is not None]
    tool_counts = [r["tool_call_count"] for r in successes if r.get("tool_call_count") is not None]

    return {
        "total_queries": total,
        "completion_rate_pct": round(100 * len(completed) / total, 1),
        "error_rate_pct": round(100 * len(failures) / total, 1),
        "avg_latency_seconds": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "avg_tool_calls": round(sum(tool_counts) / len(tool_counts), 1) if tool_counts else None,
    }


def count_excluded_by_version(records: list[dict], current_version: str) -> int:
    """
    Returns how many records are tagged with a prompt_version other
    than current_version (including records from before this tagging
    existed, which have no prompt_version field at all). Used to warn
    the user that some accumulated results are stale relative to the
    current prompt, rather than letting them silently vanish from the
    metrics with no explanation.
    """
    return sum(1 for r in records if r.get("prompt_version") != current_version)


def format_markdown_table(metrics: dict) -> str:
    """Formats computed metrics as a markdown table, ready to paste into the README."""
    if metrics["total_queries"] == 0:
        return "No evaluation results yet. Run `python evaluation/run_eval.py` first."

    lines = [
        "| Metric | Result |",
        "|---|---|",
        f"| Queries evaluated | {metrics['total_queries']} |",
        f"| Task completion rate | {metrics['completion_rate_pct']}% |",
        f"| Error rate | {metrics['error_rate_pct']}% |",
        f"| Avg. latency per query | {metrics['avg_latency_seconds']}s |" if metrics["avg_latency_seconds"] is not None else "| Avg. latency per query | N/A |",
        f"| Avg. tool calls per query | {metrics['avg_tool_calls']} |" if metrics["avg_tool_calls"] is not None else "| Avg. tool calls per query | N/A |",
    ]
    return "\n".join(lines)


def write_manual_scoring_template(records: list[dict], template_path: str = MANUAL_TEMPLATE_PATH) -> int:
    """
    Writes a CSV with one row per successfully-completed query, an
    empty personalization_score_1_to_5 column, and a preview of the
    drafted output to score against. Returns the row count written.
    """
    completed = [r for r in records if r.get("organize_results_called")]
    with open(template_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "query", "output_preview", "personalization_score_1_to_5"])
        for r in completed:
            writer.writerow([r["id"], r["query"], r["final_output_preview"][:300], ""])
    return len(completed)


def main():
    from app.agent import PROMPT_VERSION

    records = load_results()
    excluded = count_excluded_by_version(records, PROMPT_VERSION)
    metrics = compute_metrics(records, filter_version=PROMPT_VERSION)

    print(f"Current prompt version: {PROMPT_VERSION}")
    if excluded > 0:
        print(
            f"Note: {excluded} previously-recorded result(s) were tagged with a "
            "different (or no) prompt version and are excluded from the metrics "
            "below — the system prompt has changed since they ran, so they no "
            "longer measure the current agent. Run evaluation/run_eval.py again "
            "to get fresh results under the current prompt."
        )
    print()
    print(format_markdown_table(metrics))

    current_version_records = [r for r in records if r.get("prompt_version") == PROMPT_VERSION]
    if current_version_records:
        n = write_manual_scoring_template(current_version_records)
        print(f"\nManual scoring template written to {MANUAL_TEMPLATE_PATH} ({n} completed queries).")
        print("Open it, read each output_preview, and fill in a 1-5 personalization score for each row.")
        print("Once filled in, the average of that column is your personalization quality metric.")


if __name__ == "__main__":
    main()
