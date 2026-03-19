"""
topic.py – POST /topic/explore endpoint
----------------------------------------
Topic Explorer Agent route.

The endpoint drives a max-2-round German clarification dialogue to
narrow a vague learning topic before handing it off to the Learning
Plan Generator.

Flow
----
  1. Validate session (404 if missing / expired)
  2. Guard: if the FAISS index is not yet built → topic_not_covered immediately
  3. Retrieve the most relevant textbook modules for the user's message
  4. Run TopicExplorerAgent.explore()
  5. Persist updated topic state back into the session
  6. Return the appropriate response model
"""

from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from backend.profiles.session_store import SessionStore, get_session_store
from backend.rag.retrieval import index_is_available, retrieve
from backend.topic_explorer.agent import TopicExplorerAgent, get_topic_explorer_agent
from backend.topic_explorer.models import (
    ClarificationOption,
    ClarificationResponse,
    ExploreResponse,
    ResolvedTopic,
    TopicExploreRequest,
    TopicNotCoveredResponse,
    TopicResolvedResponse,
    initial_topic_state,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/topic", tags=["topic-explorer"])


# ── Route ──────────────────────────────────────────────────────────────────────


@router.post(
    "/explore",
    response_model=ExploreResponse,
    summary="Explore and clarify a learning topic (German dialogue)",
)
def explore_topic(
    body: TopicExploreRequest,
    store: SessionStore = Depends(get_session_store),
    agent: TopicExplorerAgent = Depends(get_topic_explorer_agent),
) -> ExploreResponse:
    """
    Drive a clarification dialogue to pin down the user's learning topic.

    - Returns ``clarification_needed`` with a German question + clickable options
      if the topic needs narrowing (max 2 rounds).
    - Returns ``topic_resolved`` once the topic is specific enough.
    - Returns ``topic_not_covered`` if the topic has no overlap with the textbook
      or if the knowledge index has not been built yet.

    The frontend should render ``options`` as clickable buttons and send the
    chosen ``value`` back as the next ``message``.
    """

    # ── 1. Validate session ────────────────────────────────────────────────────
    session = store.get_session(body.session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{body.session_id}' not found or has expired. "
                   "Create a new session with POST /users/{{user_id}}/sessions.",
        )

    # ── 2. Guard: index must be available ─────────────────────────────────────
    if not index_is_available():
        log.warning("Topic explore called but FAISS index is not available.")
        return TopicNotCoveredResponse(
            message=(
                "Das Lehrbuch wurde noch nicht verarbeitet. "
                "Bitte führe zuerst POST /modules/build aus, "
                "um den Wissensindex aufzubauen."
            ),
            suggestions=[],
        )

    # ── 3. Retrieve relevant textbook modules ──────────────────────────────────
    try:
        retrieval_result = retrieve(
            question=body.message,
            top_k_chunks=4,
            top_k_images=0,
        )
        module_titles: List[str] = [
            m["title"] for m in retrieval_result.get("used_modules", [])
        ]
    except Exception as exc:
        log.exception("Retrieval failed during topic exploration: %s", exc)
        module_titles = []

    # ── 4. Load (or initialise) topic state from session ──────────────────────
    topic_state = store.get_topic_state(body.session_id) or initial_topic_state()

    # ── 5. Run the agent ───────────────────────────────────────────────────────
    action, updated_state, payload = agent.explore(
        message=body.message,
        topic_state=topic_state,
        module_titles=module_titles,
    )

    # ── 6. Persist updated state ───────────────────────────────────────────────
    store.set_topic_state(body.session_id, updated_state)

    # ── 7. Build and return response ───────────────────────────────────────────
    if action == "clarify":
        raw_options = payload.get("options", [])
        options = [
            ClarificationOption(
                label=opt.get("label", ""),
                value=opt.get("value", ""),
            )
            for opt in raw_options
            if opt.get("label") and opt.get("value")
        ]
        return ClarificationResponse(
            question=payload.get("question", "Können Sie Ihr Thema genauer beschreiben?"),
            options=options,
        )

    if action == "resolve":
        return TopicResolvedResponse(
            topic=ResolvedTopic(
                domain=payload.get("domain") or updated_state.get("domain") or body.message,
                focus=payload.get("focus") or updated_state.get("focus"),
                scope=payload.get("scope") or updated_state.get("scope"),
            )
        )

    # action == "not_covered" (or any unexpected value)
    suggestions = payload.get("suggestions", [])
    if not suggestions and module_titles:
        # Fallback: suggest the actually retrieved modules as related topics
        suggestions = module_titles[:3]

    return TopicNotCoveredResponse(
        message=payload.get(
            "not_covered_message",
            "Dieses Thema ist leider nicht im Lehrbuch enthalten. "
            "Hier sind einige verwandte Themen, die im Buch behandelt werden:",
        ),
        suggestions=suggestions,
    )
