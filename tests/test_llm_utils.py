"""
Tests for llm_utils.py.

extract_text() used to live inside app/agent.py, which meant the
tools (draft_cold_email, critique_email) couldn't import it without a
circular dependency — and indeed didn't, which is exactly what caused
a real live crash when Gemini returned list-shaped content directly
to those tools. This file tests the extracted, shared version.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_utils import extract_text


def test_extract_text_handles_plain_string():
    assert extract_text("Hello world") == "Hello world"
    print("PASS: extract_text handles a plain string")


def test_extract_text_handles_list_of_blocks():
    content = [{"type": "text", "text": "Hello from a block", "extras": {"signature": "abc"}}]
    assert extract_text(content) == "Hello from a block"
    print("PASS: extract_text handles Gemini's list-of-content-blocks format")


def test_extract_text_handles_multiple_blocks():
    content = [{"type": "text", "text": "First part"}, {"type": "text", "text": "Second part"}]
    assert extract_text(content) == "First part\nSecond part"
    print("PASS: extract_text joins multiple text blocks")


def test_extract_text_handles_empty_and_none():
    assert extract_text(None) == ""
    assert extract_text("") == ""
    assert extract_text([]) == ""
    print("PASS: extract_text handles empty/None content without raising")


def test_extract_text_ignores_blocks_without_text_key():
    """Confirms a non-text block (e.g. a tool-use block) doesn't crash or contribute garbage to the result."""
    content = [{"type": "text", "text": "Real content"}, {"type": "tool_use", "id": "x"}]
    assert extract_text(content) == "Real content"
    print("PASS: blocks without a text key are safely ignored")


if __name__ == "__main__":
    test_extract_text_handles_plain_string()
    test_extract_text_handles_list_of_blocks()
    test_extract_text_handles_multiple_blocks()
    test_extract_text_handles_empty_and_none()
    test_extract_text_ignores_blocks_without_text_key()
    print("\nAll tests passed.")
