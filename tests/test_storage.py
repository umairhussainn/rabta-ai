"""
Tests for storage.py.

Every test uses a temporary SQLite file (created fresh, deleted after)
so the real data/sessions.db is never read from or written to during
testing.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
import sqlite3
from storage import init_db, save_session, get_all_sessions, get_session


def _temp_db_path() -> str:
    """Creates a fresh temp file path for one test's database — not opened, just reserved."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.remove(path)  # let init_db create it fresh, proving init_db itself works
    return path


def test_init_db_creates_table():
    """Confirms init_db creates a fresh database with the sessions table."""
    db_path = _temp_db_path()
    assert init_db(db_path) is True
    assert os.path.exists(db_path)
    os.remove(db_path)
    print("PASS: init_db creates a fresh database file with the sessions table")


def test_init_db_is_idempotent():
    """Confirms calling init_db twice (e.g. on every app startup) doesn't fail or wipe data."""
    db_path = _temp_db_path()
    init_db(db_path)
    save_session("Find fintech startups", "AI services", "some output", db_path)
    init_db(db_path)  # second call, simulating a second app startup
    sessions = get_all_sessions(db_path=db_path)
    assert len(sessions) == 1
    os.remove(db_path)
    print("PASS: init_db is safe to call multiple times, doesn't wipe existing data")


def test_save_and_retrieve_session():
    """Confirms a saved session comes back with all fields intact."""
    db_path = _temp_db_path()
    init_db(db_path)
    row_id = save_session("Find 3 EdTech startups in Lahore", "AI integration", "Company: Taleemabad...", db_path)
    assert row_id is not None

    session = get_session(row_id, db_path=db_path)
    assert session is not None
    assert session["query"] == "Find 3 EdTech startups in Lahore"
    assert session["service_offering"] == "AI integration"
    assert session["output"] == "Company: Taleemabad..."
    assert session["created_at"]  # timestamp is present
    os.remove(db_path)
    print("PASS: saved session retrieves with all fields intact")


def test_sessions_ordered_most_recent_first():
    """Confirms get_all_sessions returns newest first, not insertion order."""
    db_path = _temp_db_path()
    init_db(db_path)
    save_session("First query", "", "output 1", db_path)
    save_session("Second query", "", "output 2", db_path)
    save_session("Third query", "", "output 3", db_path)

    sessions = get_all_sessions(db_path=db_path)
    assert [s["query"] for s in sessions] == ["Third query", "Second query", "First query"]
    os.remove(db_path)
    print("PASS: sessions returned most-recent-first")


def test_get_all_sessions_respects_limit():
    """Confirms the limit parameter actually caps how many rows come back."""
    db_path = _temp_db_path()
    init_db(db_path)
    for i in range(5):
        save_session(f"Query {i}", "", f"output {i}", db_path)

    sessions = get_all_sessions(limit=2, db_path=db_path)
    assert len(sessions) == 2
    os.remove(db_path)
    print("PASS: get_all_sessions respects the limit parameter")


def test_save_session_rejects_empty_query():
    """Confirms an empty query is rejected (returns None) rather than saved as junk."""
    db_path = _temp_db_path()
    init_db(db_path)
    result = save_session("", "AI services", "output", db_path)
    assert result is None
    assert get_all_sessions(db_path=db_path) == []
    os.remove(db_path)
    print("PASS: empty query rejected, not saved")


def test_get_session_returns_none_for_missing_id():
    """Confirms requesting a nonexistent session id returns None, not an error."""
    db_path = _temp_db_path()
    init_db(db_path)
    save_session("Real query", "", "output", db_path)
    result = get_session(9999, db_path=db_path)
    assert result is None
    os.remove(db_path)
    print("PASS: missing session id returns None cleanly")


def test_save_session_handles_write_failure_gracefully():
    """
    Confirms a failing write (simulated by pointing at an invalid/
    unwritable path) returns None instead of raising — the app
    should keep working even if history can't be saved.
    """
    # A path with a null byte is guaranteed invalid on every OS,
    # simulating a write failure without relying on filesystem
    # permissions (which behave inconsistently across CI/dev machines).
    invalid_path = "/nonexistent_dir_xyz/\x00/sessions.db"
    result = save_session("Some query", "", "output", invalid_path)
    assert result is None
    print("PASS: write failure handled gracefully, returns None instead of raising")


def test_get_all_sessions_handles_missing_db_gracefully():
    """Confirms reading from a database that was never initialized returns an empty list, not an error."""
    db_path = _temp_db_path()  # created path, but init_db never called, no table exists
    sessions = get_all_sessions(db_path=db_path)
    assert sessions == []
    if os.path.exists(db_path):
        os.remove(db_path)
    print("PASS: reading an uninitialized database returns an empty list, not an error")


if __name__ == "__main__":
    test_init_db_creates_table()
    test_init_db_is_idempotent()
    test_save_and_retrieve_session()
    test_sessions_ordered_most_recent_first()
    test_get_all_sessions_respects_limit()
    test_save_session_rejects_empty_query()
    test_get_session_returns_none_for_missing_id()
    test_save_session_handles_write_failure_gracefully()
    test_get_all_sessions_handles_missing_db_gracefully()
    print("\nAll tests passed.")
