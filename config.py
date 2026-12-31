"""
Central configuration loader for Rabta AI.
Every tool and the agent itself imports keys from here — never read
os.environ directly elsewhere, so we have one place to check when a
key is missing.
"""
import os
from dotenv import load_dotenv

load_dotenv()


def _key(name: str) -> str | None:
    """
    Reads a key from the environment, treating the untouched
    .env.example placeholders (e.g. "your_gemini_key_here") as unset,
    so a freshly copied .env shows the "missing key" banner instead of
    failing later with a confusing API authentication error.
    """
    value = (os.getenv(name) or "").strip()
    if not value or (value.startswith("your_") and value.endswith("_here")):
        return None
    return value


GEMINI_API_KEY = _key("GEMINI_API_KEY")
SERPAPI_KEY = _key("SERPAPI_KEY")
HUNTER_API_KEY = _key("HUNTER_API_KEY")

# Which Gemini model every LLM call uses. Defaults to Flash-Lite: the
# free tier counts quota per model, and plain Flash allows only 20
# requests/day, about one small run of this agent. Override in .env
# (e.g. GEMINI_MODEL=gemini-flash-latest) without touching code.
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-flash-lite-latest"

# Relative paths resolve against the project root, not the current
# directory, so history lands in the same database no matter where
# `streamlit run` is launched from.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.getenv("DATABASE_PATH") or "./data/sessions.db"
if not os.path.isabs(DATABASE_PATH):
    DATABASE_PATH = os.path.normpath(os.path.join(PROJECT_ROOT, DATABASE_PATH))

REQUIRED_KEYS = {
    "GEMINI_API_KEY": GEMINI_API_KEY,
    "SERPAPI_KEY": SERPAPI_KEY,
    "HUNTER_API_KEY": HUNTER_API_KEY,
}


def check_keys(required: list[str] | None = None, values: dict | None = None) -> list[str]:
    """
    Returns a list of missing key names.

    - `required`: subset of key names to check (e.g. a tool that only
      needs SERPAPI_KEY passes ["SERPAPI_KEY"]) — lets us build/test
      tools one at a time as keys arrive, instead of blocking on all
      of them.
    - `values`: optional dict of {name: value} to check against
      instead of the module-level snapshot. Callers should pass their
      own imported variable here (e.g. {"SERPAPI_KEY": SERPAPI_KEY})
      so this works correctly under test mocking and doesn't rely on
      a stale snapshot taken at import time.
    """
    source = values if values is not None else REQUIRED_KEYS
    check_against = required or list(source.keys())
    return [name for name in check_against if not source.get(name)]
