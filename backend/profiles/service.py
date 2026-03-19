"""
service.py
----------
Business logic layer for the learner profile system.

``ProfileService`` orchestrates the ``UserRepository`` (SQLite) and the
``SessionStore`` (in-memory).  It is the single place where cross-cutting
rules live:

  - A session can only be read/written by the user who created it.
  - A profile can only be upserted for an existing user.
  - Resolving a profile merges session overrides with the persistent baseline.

The service raises ``fastapi.HTTPException`` directly so route handlers stay
thin.  If you later split into a service layer without FastAPI, swap out the
exception type here.
"""

from __future__ import annotations

from fastapi import HTTPException, status

from backend.profiles.models import (
    LearnerDimensions,
    ProfileResponse,
    ProfileUpsertRequest,
    ResolvedProfileResponse,
    SessionCreateRequest,
    SessionResponse,
    SessionUpdateRequest,
    UserCreate,
    UserResponse,
)
from backend.profiles.repository import UserRepository
from backend.profiles.session_store import SessionStore


class ProfileService:
    """
    Orchestrates user, profile, and session operations.

    Parameters
    ----------
    repo  : UserRepository   — SQLite-backed user + profile CRUD
    store : SessionStore     — in-memory session store
    """

    def __init__(self, repo: UserRepository, store: SessionStore) -> None:
        self._repo = repo
        self._store = store

    # ── Users ──────────────────────────────────────────────────────────────────

    def create_user(self, req: UserCreate) -> UserResponse:
        """Create and persist a new user."""
        return self._repo.create_user(display_name=req.display_name)

    def get_user(self, user_id: str) -> UserResponse:
        """Return the user or raise 404."""
        user = self._repo.get_user(user_id)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User '{user_id}' not found.",
            )
        return user

    # ── Persistent profiles ────────────────────────────────────────────────────

    def upsert_profile(self, user_id: str, req: ProfileUpsertRequest) -> ProfileResponse:
        """
        Create or replace the persistent didactic profile for *user_id*.
        Raises 404 if the user does not exist.
        """
        self.get_user(user_id)  # ensures the FK constraint is satisfied
        dims = LearnerDimensions(
            learning_goal=req.learning_goal,
            prior_knowledge=req.prior_knowledge,
            learning_mode=req.learning_mode,
            time_budget=req.time_budget,
        )
        return self._repo.upsert_profile(user_id, dims)

    def get_profile(self, user_id: str) -> ProfileResponse:
        """
        Return the persistent profile or raise 404.
        Also raises 404 if the user itself does not exist.
        """
        self.get_user(user_id)  # 404 if no user
        profile = self._repo.get_profile(user_id)
        if profile is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No persistent profile found for user '{user_id}'. "
                       "Create one with POST /users/{user_id}/profile.",
            )
        return profile

    # ── Sessions ───────────────────────────────────────────────────────────────

    def create_session(self, user_id: str, req: SessionCreateRequest) -> SessionResponse:
        """
        Create a new learning session for *user_id*.
        Raises 404 if the user does not exist.
        """
        self.get_user(user_id)  # validate user before creating session
        return self._store.create_session(user_id=user_id, req=req)

    def get_session(self, session_id: str) -> SessionResponse:
        """
        Return the session or raise 404 (not found) / 410 (expired).
        """
        session = self._store.get_session(session_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found or has expired.",
            )
        return session

    def update_session(
        self,
        user_id: str,
        session_id: str,
        req: SessionUpdateRequest,
    ) -> SessionResponse:
        """
        Apply a partial update to a session.
        Raises 404 if the session does not exist or has expired.
        Raises 403 if the session does not belong to *user_id*.
        """
        # Verify the session exists and belongs to this user
        session = self.get_session(session_id)  # raises 404 if missing
        if session.user_id != user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This session does not belong to the specified user.",
            )
        updated = self._store.update_session(session_id=session_id, update=req)
        if updated is None:
            # Race condition: session expired between the check and the update
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' expired before update could be applied.",
            )
        return updated

    # ── Resolved / merged profile ──────────────────────────────────────────────

    def resolve_profile(self, session_id: str) -> ResolvedProfileResponse:
        """
        Return the effective merged profile for a given session.

        Merge rules (highest priority first):
          1. Session-level dimension  → source = "session"
          2. Persistent profile dim   → source = "profile"
          3. Neither set              → value = None, source = "unset"
        """
        session = self.get_session(session_id)  # raises 404 if missing

        # Try to load the persistent profile (may not exist — that's fine)
        persistent = self._repo.get_profile(session.user_id)

        def _resolve(session_val, profile_val):
            """Return (effective_value, source_tag)."""
            if session_val is not None:
                return session_val, "session"
            if persistent is not None and profile_val is not None:
                return profile_val, "profile"
            return None, "unset"

        lg, src_lg   = _resolve(session.learning_goal,   getattr(persistent, "learning_goal",   None) if persistent else None)
        pk, src_pk   = _resolve(session.prior_knowledge, getattr(persistent, "prior_knowledge", None) if persistent else None)
        lm, src_lm   = _resolve(session.learning_mode,   getattr(persistent, "learning_mode",   None) if persistent else None)
        tb, src_tb   = _resolve(session.time_budget,     getattr(persistent, "time_budget",     None) if persistent else None)

        return ResolvedProfileResponse(
            learning_goal=lg,
            prior_knowledge=pk,
            learning_mode=lm,
            time_budget=tb,
            source_learning_goal=src_lg,
            source_prior_knowledge=src_pk,
            source_learning_mode=src_lm,
            source_time_budget=src_tb,
        )
