"""
Shared LLM response normalization.

Lives in its own low-level module (not inside app/agent.py, where it
originally lived) specifically so tools can import it without a
circular dependency — app/agent.py imports the tools, so the tools
can't import back from app/agent.py.

This gap is exactly what caused a real bug: draft_cold_email and
critique_email both called response.content.strip() directly,
assuming Gemini always returns a plain string. Gemini sometimes
returns content as a list of content blocks instead (each a dict with
a "text" key, plus metadata like thought signatures) — when that
happened, .strip() raised "'list' object has no attribute 'strip'",
which was hit live in real testing. app/agent.py had already been
fixed for this in its own extract_text(), but that fix never reached
the tools since it lived in the wrong place to be shared safely.
"""


def extract_text(content) -> str:
    """
    Normalizes an LLM message's .content into a plain string.

    Gemini responses sometimes come back as a plain string, and
    sometimes as a list of content blocks (each a dict with a "text"
    key, plus extra metadata like thought signatures) depending on
    the response. Anything downstream that assumes .content is
    always a string breaks on the list form. This normalizes both to
    one string.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content) if content else ""
