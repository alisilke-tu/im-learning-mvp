"""
session_store.py
----------------
In-memory store for ephemeral learning sessions.

Sessions have a 24-hour TTL and are lost when the server restarts.
This is intentional: sessions are short-lived, topic-focused learning
contexts. Persistent data lives in SQLite (see repository.py).

A module-level singleton (``_store``) is shared across all requests.
The FastAPI dependency ``get_session_store()`` exposes it for DI.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from backend.profiles.models import (
    LearningGoal,
    LearningMode,
    PriorKnowledge,
    SessionCreateRequest,
    SessionResponse,
    SessionUpdateRequest,
    TimeBudget,
)

_SESSION_TTL_HOURS = 24


# ── Internal data structure (not exposed via API) ─────────────────────────────


@dataclass
class _SessionData:
    """Raw mutable session state stored in memory."""
    session_id:      str
    user_id:         str
    topic:           Optional[str]
    learning_goal:   Optional[LearningGoal]
    prior_knowledge: Optional[PriorKnowledge]
    learning_mode:   Optional[LearningMode]
    time_budget:     Optional[TimeBudget]
    created_at:      datetime
    expires_at:      datetime
    # Topic Explorer state — not exposed in SessionResponse
    topic_state:     Optional[Dict[str, Any]] = field(default=None)
    # Course Generator history — tracks sections already covered in this session
    section_history: List[Dict[str, str]] = field(default_factory=list)

    def to_response(self) -> SessionResponse:
        return SessionResponse(
            session_id=self.session_id,
            user_id=self.user_id,
            topic=self.topic,
            learning_goal=self.learning_goal,
            prior_knowledge=self.prior_knowledge,
            learning_mode=self.learning_mode,
            time_budget=self.time_budget,
            created_at=self.created_at,
            expires_at=self.expires_at,
        )

    @property
    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) >= self.expires_at


# ── Store ──────────────────────────────────────────────────────────────────────


class SessionStore:
    """
    Thread-safe* in-memory session store.

    (*) CPython GIL provides adequate protection for dict reads/writes
    within a single-process FastAPI/uvicorn deployment.
    For multi-worker deployments, replace this with Redis or SQLite.
    """

    def __init__(self) -> None:
        self._sessions: Dict[str, _SessionData] = {}

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _purge_expired(self) -> None:
        """Remove expired sessions to prevent unbounded memory growth."""
        expired_keys = [sid for sid, s in self._sessions.items() if s.is_expired]
        for key in expired_keys:
            del self._sessions[key]

    # ── Public API ─────────────────────────────────────────────────────────────

    def create_session(
        self,
        user_id: str,
        req: SessionCreateRequest,
    ) -> SessionResponse:
        """Create a new session and return it."""
        self._purge_expired()
        now = datetime.now(timezone.utc)
        session = _SessionData(
            session_id=str(uuid.uuid4()),
            user_id=user_id,
            topic=req.topic,
            learning_goal=req.learning_goal,
            prior_knowledge=req.prior_knowledge,
            learning_mode=req.learning_mode,
            time_budget=req.time_budget,
            created_at=now,
            expires_at=now + timedelta(hours=_SESSION_TTL_HOURS),
        )
        self._sessions[session.session_id] = session
        return session.to_response()

    def get_session(self, session_id: str) -> Optional[SessionResponse]:
        """
        Return the session or ``None`` if not found / expired.
        Expired sessions are purged lazily on access.
        """
        self._purge_expired()
        session = self._sessions.get(session_id)
        if session is None or session.is_expired:
            return None
        return session.to_response()

    def update_session(
        self,
        session_id: str,
        update: SessionUpdateRequest,
    ) -> Optional[SessionResponse]:
        """
        Apply a partial update to an existing session.
        Only non-None fields in ``update`` overwrite current values.
        Returns ``None`` if the session does not exist or has expired.
        """
        self._purge_expired()
        session = self._sessions.get(session_id)
        if session is None or session.is_expired:
            return None

        # Only overwrite fields that were explicitly provided
        if update.topic is not None:
            session.topic = update.topic
        if update.learning_goal is not None:
            session.learning_goal = update.learning_goal
        if update.prior_knowledge is not None:
            session.prior_knowledge = update.prior_knowledge
        if update.learning_mode is not None:
            session.learning_mode = update.learning_mode
        if update.time_budget is not None:
            session.time_budget = update.time_budget

        return session.to_response()

    def get_user_sessions(self, user_id: str) -> List[SessionResponse]:
        """Return all active (non-expired) sessions for a given user."""
        self._purge_expired()
        return [
            s.to_response()
            for s in self._sessions.values()
            if s.user_id == user_id and not s.is_expired
        ]

    # ── Topic Explorer state ───────────────────────────────────────────────────

    def get_topic_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Return the topic_state dict for a session, or ``None`` if the session
        does not exist, has expired, or has no topic state yet.
        """
        session = self._sessions.get(session_id)
        if session is None or session.is_expired:
            return None
        return session.topic_state

    def set_topic_state(self, session_id: str, state: Dict[str, Any]) -> bool:
        """
        Persist an updated topic_state dict into the session.

        Returns
        -------
        True  — state was stored successfully.
        False — session not found or already expired.
        """
        session = self._sessions.get(session_id)
        if session is None or session.is_expired:
            return False
        session.topic_state = state
        return True



    # ── Section history (Course Generator) ────────────────────────────────────

    def get_section_history(self, session_id: str) -> List[Dict[str, str]]:
        """Return ordered list of {id, title} dicts for sections already generated."""
        session = self._sessions.get(session_id)
        if session is None or session.is_expired:
            return []
        return list(session.section_history)

    def add_to_section_history(
        self, session_id: str, section_id: str, section_title: str
    ) -> bool:
        """
        Append a completed section to the session history.
        Silently ignores duplicate section_ids.
        Returns False if the session is not found or expired.
        """
        session = self._sessions.get(session_id)
        if session is None or session.is_expired:
            return False
        if not any(s["id"] == section_id for s in session.section_history):
            session.section_history.append({"id": section_id, "title": section_title})
        return True


# ── Module-level singleton + FastAPI dependency ────────────────────────────────

_store = SessionStore()


def get_session_store() -> SessionStore:
    """
    FastAPI dependency that returns the shared ``SessionStore`` singleton.

    Usage in a route:
        @router.post("/...")
        def my_route(store: SessionStore = Depends(get_session_store)):
            ...
    """
    return _store
