"""
profiles.py – /users and /sessions endpoints
--------------------------------------------
FastAPI router for the learner profile system.

Endpoints
---------
Users
  POST  /users                                  → create user
  GET   /users/{user_id}                        → get user

Persistent profile
  POST  /users/{user_id}/profile                → upsert persistent profile
  GET   /users/{user_id}/profile                → get persistent profile

Learning sessions (in-memory, 24 h TTL)
  POST  /users/{user_id}/sessions               → create session
  GET   /users/{user_id}/sessions/{session_id}  → get session
  PATCH /users/{user_id}/sessions/{session_id}  → update session dims/topic

Resolved / merged profile
  GET   /sessions/{session_id}/resolve          → effective merged profile
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from backend.profiles.db import get_db_connection
from backend.profiles.models import (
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
from backend.profiles.service import ProfileService
from backend.profiles.session_store import SessionStore, get_session_store

log = logging.getLogger(__name__)
router = APIRouter(tags=["profiles"])


# ── Dependency injection ──────────────────────────────────────────────────────


def get_profile_service(
    store: SessionStore = Depends(get_session_store),
) -> ProfileService:
    """
    FastAPI dependency that builds a ``ProfileService`` for each request.

    The SQLite connection is opened, used, and committed/closed within the
    scope of a single request via the ``get_db_connection`` context manager.
    The in-memory ``SessionStore`` singleton is injected via ``Depends``.
    """
    with get_db_connection() as conn:
        yield ProfileService(repo=UserRepository(conn), store=store)


# ── User endpoints ────────────────────────────────────────────────────────────


@router.post(
    "/users",
    response_model=UserResponse,
    status_code=201,
    summary="Create a new learner",
)
def create_user(
    body: UserCreate,
    service: ProfileService = Depends(get_profile_service),
) -> UserResponse:
    """
    Register a new learner.  Returns a server-assigned ``user_id`` (UUID v4)
    that the client must store for all subsequent calls.
    """
    user = service.create_user(body)
    log.info("User created: %s (display_name=%r)", user.user_id, user.display_name)
    return user


@router.get(
    "/users/{user_id}",
    response_model=UserResponse,
    summary="Get a learner by ID",
)
def get_user(
    user_id: str,
    service: ProfileService = Depends(get_profile_service),
) -> UserResponse:
    return service.get_user(user_id)


# ── Persistent profile endpoints ──────────────────────────────────────────────


@router.post(
    "/users/{user_id}/profile",
    response_model=ProfileResponse,
    status_code=200,
    summary="Create or update the persistent learner profile",
)
def upsert_profile(
    user_id: str,
    body: ProfileUpsertRequest,
    service: ProfileService = Depends(get_profile_service),
) -> ProfileResponse:
    """
    Set one or more of the four didactic dimensions for a user.
    Fields left as ``null`` in the request will be stored as NULL in the DB
    (i.e. this is a full upsert, not a partial patch).
    """
    profile = service.upsert_profile(user_id, body)
    log.info("Profile upserted for user %s", user_id)
    return profile


@router.get(
    "/users/{user_id}/profile",
    response_model=ProfileResponse,
    summary="Get the persistent learner profile",
)
def get_profile(
    user_id: str,
    service: ProfileService = Depends(get_profile_service),
) -> ProfileResponse:
    return service.get_profile(user_id)


# ── Session endpoints ─────────────────────────────────────────────────────────


@router.post(
    "/users/{user_id}/sessions",
    response_model=SessionResponse,
    status_code=201,
    summary="Start a new learning session",
)
def create_session(
    user_id: str,
    body: SessionCreateRequest,
    service: ProfileService = Depends(get_profile_service),
) -> SessionResponse:
    """
    Create a topic-specific learning session for a user.
    Session-level dimensions override the persistent profile when resolving.
    Sessions expire automatically after 24 hours.
    """
    session = service.create_session(user_id, body)
    log.info("Session created: %s for user %s (topic=%r)", session.session_id, user_id, session.topic)
    return session


@router.get(
    "/users/{user_id}/sessions/{session_id}",
    response_model=SessionResponse,
    summary="Get a learning session",
)
def get_session(
    user_id: str,
    session_id: str,
    service: ProfileService = Depends(get_profile_service),
) -> SessionResponse:
    """
    Returns the session.  The ``user_id`` path segment is validated for
    ownership — a 403 is raised if the session belongs to a different user.
    """
    session = service.get_session(session_id)
    # Ownership check (session_id is globally unique UUIDs, but be explicit)
    from fastapi import HTTPException, status as http_status
    if session.user_id != user_id:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="This session does not belong to the specified user.",
        )
    return session


@router.patch(
    "/users/{user_id}/sessions/{session_id}",
    response_model=SessionResponse,
    summary="Update a learning session's dimensions or topic",
)
def update_session(
    user_id: str,
    session_id: str,
    body: SessionUpdateRequest,
    service: ProfileService = Depends(get_profile_service),
) -> SessionResponse:
    """
    Partially update a session.  Only non-null fields in the request body
    will overwrite the current values.
    """
    return service.update_session(user_id=user_id, session_id=session_id, req=body)


# ── Resolved profile endpoint ─────────────────────────────────────────────────


@router.get(
    "/sessions/{session_id}/resolve",
    response_model=ResolvedProfileResponse,
    summary="Get the effective merged learner profile for a session",
)
def resolve_profile(
    session_id: str,
    service: ProfileService = Depends(get_profile_service),
) -> ResolvedProfileResponse:
    """
    Returns the effective merged didactic profile for a session.

    Merge priority:
      1. Session-level dimension (source = ``"session"``)
      2. User's persistent profile (source = ``"profile"``)
      3. Not set at either level   (source = ``"unset"``,  value = ``null``)

    This endpoint is the main integration point for the Learning Plan
    Generator, Course Generator, and Adaptive RAG formatting pipeline.
    """
    return service.resolve_profile(session_id)
