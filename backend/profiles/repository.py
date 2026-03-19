"""
repository.py
-------------
Data-access layer for persistent learner profile data stored in SQLite.

``UserRepository`` is initialized with an open ``sqlite3.Connection`` and
performs all reads/writes within that connection's transaction.  The caller
(service layer or FastAPI dependency) is responsible for opening, committing,
and closing the connection.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Optional

from backend.profiles.models import (
    LearnerDimensions,
    LearningGoal,
    LearningMode,
    PriorKnowledge,
    ProfileResponse,
    TimeBudget,
    UserResponse,
)


def _utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _row_to_user(row: sqlite3.Row) -> UserResponse:
    return UserResponse(
        user_id=row["user_id"],
        display_name=row["display_name"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def _row_to_profile(row: sqlite3.Row) -> ProfileResponse:
    return ProfileResponse(
        user_id=row["user_id"],
        learning_goal=LearningGoal(row["learning_goal"]) if row["learning_goal"] else None,
        prior_knowledge=PriorKnowledge(row["prior_knowledge"]) if row["prior_knowledge"] else None,
        learning_mode=LearningMode(row["learning_mode"]) if row["learning_mode"] else None,
        time_budget=TimeBudget(row["time_budget"]) if row["time_budget"] else None,
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


class UserRepository:
    """
    CRUD operations for the ``users`` and ``user_profiles`` tables.

    Parameters
    ----------
    conn : sqlite3.Connection
        An already-open connection — the repository does NOT manage it.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # ── Users ──────────────────────────────────────────────────────────────────

    def create_user(self, display_name: Optional[str] = None) -> UserResponse:
        """Insert a new user row and return it."""
        user_id = str(uuid.uuid4())
        now = _utcnow_iso()
        self._conn.execute(
            "INSERT INTO users (user_id, display_name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (user_id, display_name, now, now),
        )
        return UserResponse(
            user_id=user_id,
            display_name=display_name,
            created_at=datetime.fromisoformat(now),
            updated_at=datetime.fromisoformat(now),
        )

    def get_user(self, user_id: str) -> Optional[UserResponse]:
        """Return the user row or ``None`` if not found."""
        row = self._conn.execute(
            "SELECT user_id, display_name, created_at, updated_at FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        return _row_to_user(row) if row else None

    # ── Persistent profiles ────────────────────────────────────────────────────

    def upsert_profile(self, user_id: str, dims: LearnerDimensions) -> ProfileResponse:
        """
        Insert or fully replace the profile for *user_id*.
        Only the fields present in ``dims`` are stored; None means "not set".
        """
        now = _utcnow_iso()
        self._conn.execute(
            """
            INSERT INTO user_profiles
                (user_id, learning_goal, prior_knowledge, learning_mode, time_budget, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                learning_goal   = excluded.learning_goal,
                prior_knowledge = excluded.prior_knowledge,
                learning_mode   = excluded.learning_mode,
                time_budget     = excluded.time_budget,
                updated_at      = excluded.updated_at
            """,
            (
                user_id,
                dims.learning_goal.value if dims.learning_goal else None,
                dims.prior_knowledge.value if dims.prior_knowledge else None,
                dims.learning_mode.value if dims.learning_mode else None,
                dims.time_budget.value if dims.time_budget else None,
                now,
            ),
        )
        return ProfileResponse(
            user_id=user_id,
            learning_goal=dims.learning_goal,
            prior_knowledge=dims.prior_knowledge,
            learning_mode=dims.learning_mode,
            time_budget=dims.time_budget,
            updated_at=datetime.fromisoformat(now),
        )

    def get_profile(self, user_id: str) -> Optional[ProfileResponse]:
        """Return the persistent profile row or ``None`` if not found."""
        row = self._conn.execute(
            """
            SELECT user_id, learning_goal, prior_knowledge, learning_mode, time_budget, updated_at
            FROM user_profiles WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
        return _row_to_profile(row) if row else None
