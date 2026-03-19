"""
db.py
-----
SQLite database setup for the persistent learner profile store.

The database file lives at   data/learner_profiles.db
(next to data/book.pdf so all persistent data is in one place).

Usage
-----
    from backend.profiles.db import get_db_connection, init_db

    init_db()                        # call once at app startup

    with get_db_connection() as conn:
        row = conn.execute("SELECT ...").fetchone()
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

# ── Paths ──────────────────────────────────────────────────────────────────────

# Two parents up from backend/profiles/ → repo root
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "learner_profiles.db"


# ── DDL ────────────────────────────────────────────────────────────────────────

_CREATE_TABLES_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    display_name TEXT,
    created_at   TEXT NOT NULL,   -- ISO-8601 UTC
    updated_at   TEXT NOT NULL    -- ISO-8601 UTC
);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id         TEXT PRIMARY KEY
                        REFERENCES users(user_id) ON DELETE CASCADE,
    learning_goal   TEXT,          -- LearningGoal enum value or NULL
    prior_knowledge TEXT,          -- PriorKnowledge enum value or NULL
    learning_mode   TEXT,          -- LearningMode enum value or NULL
    time_budget     TEXT,          -- TimeBudget enum value or NULL
    updated_at      TEXT NOT NULL  -- ISO-8601 UTC
);
"""


# ── Public API ─────────────────────────────────────────────────────────────────


def init_db() -> None:
    """
    Create the database file and all required tables if they do not yet exist.
    Safe to call multiple times (uses CREATE TABLE IF NOT EXISTS).
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.executescript(_CREATE_TABLES_SQL)
        conn.commit()
    finally:
        conn.close()


@contextmanager
def get_db_connection() -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager that yields an open SQLite connection with:
      - ``row_factory = sqlite3.Row``  (allows column-name access)
      - ``PRAGMA foreign_keys = ON``   (enforces FK constraints)

    The connection is automatically committed and closed on exit.
    On exception it is rolled back.

    Example
    -------
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
    """
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
