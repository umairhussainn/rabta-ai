"""
Tool 5: Results organizer.

This is the last step before the agent's final answer — it takes
everything gathered across Tools 1-4 (company name, website, email,
summary, drafted email) and validates/formats it into one clean,
consistent structure. This is what makes the final output reliable
and presentable rather than the agent free-styling a summary in
prose, which tends to drop fields or format inconsistently across runs.

Design choice: the agent will have gathered results as it went (one
company at a time, via multiple tool calls), so this tool accepts a
JSON string representing a list of company entries and validates each
one against a Pydantic schema. A malformed individual entry is
skipped with a note, not a fatal error for the whole batch — one bad
entry from earlier steps shouldn't lose all the other found companies.
"""
import json
from langchain.tools import tool
from pydantic import BaseModel, ValidationError, Field
from tools.email_finder_tool import get_email_record


class CompanyResult(BaseModel):
    """
    The canonical shape of one finished result. Fields are deliberately
    permissive (most Optional with sensible defaults) because upstream
    tools may have failed partially — e.g. no email found, but we still
    want to report the company and its draft email.
    """
    company_name: str
    website: str = "Not found"
    email: str = "Not found"
    email_verified: bool = False
    company_summary: str = "No summary available"
    draft_email: str = "No draft generated"


def _parse_entries(raw_results: str) -> list[dict]:
    """
    Parses the raw JSON string into a list of dicts. Separated out
    so parsing errors can be tested directly.
    """
    parsed = json.loads(raw_results)
    if isinstance(parsed, dict):
        # Handle the case where the agent passes a single company
        # object instead of a list — treat it as a one-item batch.
        parsed = [parsed]
    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON list of company result objects.")
    return parsed


def _organize(raw_results: str) -> tuple[list[CompanyResult], list[str]]:
    """
    Validates each entry against CompanyResult. Returns (valid results,
    list of error notes for skipped entries) so the caller can report
    both what worked and what didn't.
    """
    entries = _parse_entries(raw_results)

    valid = []
    errors = []
    for i, entry in enumerate(entries):
        try:
            valid.append(CompanyResult(**entry))
        except ValidationError as e:
            company_hint = entry.get("company_name", f"entry #{i+1}") if isinstance(entry, dict) else f"entry #{i+1}"
            errors.append(f"Skipped '{company_hint}': {e.errors()[0]['msg']}")

    return valid, errors


def email_label(email: str) -> str:
    """
    Describes how far an address can be trusted, from Hunter.io's own
    record. The agent's email_verified flag is deliberately ignored: a
    live run marked a 79%-confidence address as "verified".
    """
    record = get_email_record(email)
    if record is None:
        return "not verified"
    label = "verified by Hunter.io" if record["verified"] else "not verified"
    if record["confidence"] is not None:
        label += f", {record['confidence']}% confidence"
    return label


def _format_output(results: list[CompanyResult], errors: list[str]) -> str:
    """Formats validated results into a clean, readable structured block per company."""
    if not results:
        return "No valid company results to organize." + (
            f" Errors: {'; '.join(errors)}" if errors else ""
        )

    blocks = []
    for r in results:
        has_email = "@" in r.email
        email_line = f"{r.email} ({email_label(r.email)})" if has_email else r.email
        blocks.append(
            f"Company: {r.company_name}\n"
            f"Website: {r.website}\n"
            f"Email: {email_line}\n"
            f"Summary: {r.company_summary}\n"
            f"Draft email: {r.draft_email}"
        )

    output = "\n\n---\n\n".join(blocks)
    if errors:
        output += "\n\n---\n\nNote: " + "; ".join(errors)
    return output


@tool
def organize_results(raw_results: str) -> str:
    """
    Compile gathered company research into a clean, structured final
    output. Input: a JSON string — either a list of objects or a
    single object — each with fields: company_name, website, email,
    email_verified, company_summary, draft_email (all optional except
    company_name; missing fields get sensible defaults).
    Output: a clean formatted block per company, ready to present as
    the agent's final answer. Invalid JSON or entries missing
    company_name are reported clearly rather than crashing the tool —
    partial results still get organized and returned.
    """
    if not raw_results or not raw_results.strip():
        return "No results provided to organize."

    try:
        results, errors = _organize(raw_results)
    except json.JSONDecodeError as e:
        return f"Could not parse results: invalid JSON ({e}). Provide a valid JSON list of company objects."
    except ValueError as e:
        return f"Could not organize results: {e}"

    return _format_output(results, errors)
