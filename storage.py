"""
SQLite persistence for Rabta AI session history.

Every agent run (query, offering, final output, timestamp) is saved
here so history survives app restarts, not just the current browser
session. Kept as a standalone module (not baked into the Streamlit
app) so it's independently testable and could be reused by a future
CLI or API frontend without dragging Streamlit along.

Design choices:
- db_path is an explicit parameter on every function, defaulting to
  config.DATABASE_PATH, rather than a module-level connection. This
  means tests can point at a temporary file and never touch the real
  data/sessions.db — no test ever risks corrupting real history.
- A failed write (disk full, permissions, locked file, invalid path)
  returns None instead of raising. Losing a history entry is a minor
  inconvenience; crashing the app over it — after the agent already
  did the real work and the user already saw the results — would be
  a much worse failure than just not persisting that one run. Both
  sqlite3.Error and the underlying OSError/ValueError filesystem
  failures are caught, since a bad path can fail at either layer.
"""
import sqlite3
import os
from datetime import datetime, timezone

from config import DATABASE_PATH


def _connect(db_path: str) -> sqlite3.Connection:
    """Opens a connection and ensures the parent directory exists."""
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    return sqlite3.connect(db_path)


def init_db(db_path: str = DATABASE_PATH) -> bool:
    """
    Creates the sessions table if it doesn't already exist. Safe to
    call on every app startup — CREATE TABLE IF NOT EXISTS is a no-op
    if the schema is already there.
    """
    try:
        conn = _connect(db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                service_offering TEXT,
                output TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()
        return True
    except (sqlite3.Error, OSError, ValueError):
        return False


def save_session(query: str, service_offering: str, output: str, db_path: str = DATABASE_PATH) -> int | None:
    """
    Saves one completed agent run. Returns the new row's id on
    success, or None on failure (never raises — see module docstring).
    """
    if not query:
        return None
    try:
        conn = _connect(db_path)
        cursor = conn.execute(
            "INSERT INTO sessions (query, service_offering, output, created_at) VALUES (?, ?, ?, ?)",
            (query, service_offering or "", output or "", datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        row_id = cursor.lastrowid
        conn.close()
        return row_id
    except (sqlite3.Error, OSError, ValueError):
        return None


def get_all_sessions(limit: int = 50, db_path: str = DATABASE_PATH) -> list[dict]:
    """
    Returns saved sessions, most recent first. Returns an empty list
    on any read failure (e.g. table doesn't exist yet) rather than
    raising — an empty history is a reasonable degraded state, a
    crashed sidebar is not.
    """
    try:
        conn = _connect(db_path)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, query, service_offering, output, created_at FROM sessions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return [dict(row) for row in rows]
    except (sqlite3.Error, OSError, ValueError):
        return []


def get_session(session_id: int, db_path: str = DATABASE_PATH) -> dict | None:
    """Returns a single session by id, or None if not found or on failure."""
    try:
        conn = _connect(db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT id, query, service_offering, output, created_at FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        conn.close()
        return dict(row) if row else None
    except (sqlite3.Error, OSError, ValueError):
        return None
