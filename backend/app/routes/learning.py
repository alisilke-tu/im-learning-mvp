"""
learning.py - /learning/plan and /learning/unit endpoints
----------------------------------------------------------
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.routes.profiles import get_profile_service
from backend.learning.course_generator import UnitRequest, UnitResponse, generate_unit
from backend.learning.learning_plan_generator import (
    LearningPlanRequest,
    LearningPlanResponse,
    generate_learning_plan,
)
from backend.profiles.service import ProfileService
from backend.profiles.session_store import SessionStore, get_session_store
from backend.rag.retrieval import index_is_available

log = logging.getLogger(__name__)
router = APIRouter(prefix="/learning", tags=["learning"])


@router.post(
    "/plan",
    response_model=LearningPlanResponse,
    summary="Generate a structured learning plan for a resolved topic",
)
def create_learning_plan(
    body: LearningPlanRequest,
    service: ProfileService = Depends(get_profile_service),
) -> LearningPlanResponse:
    """
    Generates a structured course plan (no content) adapted to the learner profile.

    Requires:
    - An active session (from POST /users/{user_id}/sessions)
    - A resolved topic with domain and focus (from POST /topic/explore)
    """
    if not index_is_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge index not available. Run the ingestion pipeline first.",
        )

    profile = service.resolve_profile(body.session_id)

    try:
        return generate_learning_plan(topic=body.topic, profile=profile)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Plan generation failed: {exc}",
        )


@router.post(
    "/unit",
    response_model=UnitResponse,
    summary="Generate content for a single course section",
)
def create_unit(
    body: UnitRequest,
    service: ProfileService = Depends(get_profile_service),
    store: SessionStore = Depends(get_session_store),
) -> UnitResponse:
    """
    Generates learning content for ONE section of a course plan - on demand.

    Personalisation layers:
    - Learner profile (prior_knowledge, learning_goal, learning_mode, time_budget)
    - Topic context anchoring (domain, focus, scope from topic explorer)
    - Section history (avoids repeating already-covered content)
    - Optional difficulty_hint ("simplify" or "deepen")

    Requires:
    - An active session
    - The section object from a previously generated learning plan
    """
    if not index_is_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge index not available. Run the ingestion pipeline first.",
        )

    profile = service.resolve_profile(body.session_id)
    topic_state = store.get_topic_state(body.session_id)
    section_history = store.get_section_history(body.session_id)

    try:
        result = generate_unit(
            section=body.section,
            profile=profile,
            topic_state=topic_state,
            section_history=section_history,
            difficulty_hint=body.difficulty_hint,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Unit generation failed: {exc}",
        )

    # Record this section in history for future continuity
    store.add_to_section_history(
        session_id=body.session_id,
        section_id=body.section.id,
        section_title=body.section.title,
    )

    return result