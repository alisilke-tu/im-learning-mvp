"""
models.py
---------
Pydantic v2 request / response schemas for the Topic Explorer Agent.

Three possible response statuses (used as a discriminator field):

  clarification_needed  → agent has a follow-up question with clickable options
  topic_resolved        → topic is specific enough; downstream generators can proceed
  topic_not_covered     → the topic has no overlap with the ingested textbook content
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ── Internal topic state (stored in _SessionData, not exposed via API) ─────────


class TopicState(TypedDict):
    """
    Mutable state object persisted inside the in-memory session data.
    Tracks progress through the clarification dialogue.
    """
    domain:               Optional[str]   # e.g. "Data Governance"
    focus:                Optional[str]   # e.g. "organisatorische Rollen"
    scope:                Optional[str]   # e.g. "mittlere bis große Unternehmen"
    clarification_count:  int             # number of clarification rounds used so far
    resolved:             bool            # True once the topic is fully determined


def initial_topic_state() -> TopicState:
    """Return a blank TopicState for a fresh exploration."""
    return TopicState(
        domain=None,
        focus=None,
        scope=None,
        clarification_count=0,
        resolved=False,
    )


# ── Request ────────────────────────────────────────────────────────────────────


class TopicExploreRequest(BaseModel):
    """Incoming request to the POST /topic/explore endpoint."""
    session_id: str = Field(..., description="Active learning session ID")
    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="User's topic description or response to a clarification option",
    )


# ── Shared sub-models ──────────────────────────────────────────────────────────


class ClarificationOption(BaseModel):
    """A single clickable option presented to the learner."""
    label: str = Field(..., description="Human-readable German button label")
    value: str = Field(..., description="Machine-readable value sent back as the next message")


class ResolvedTopic(BaseModel):
    """The final resolved learning topic returned to downstream generators."""
    domain: str                   = Field(..., description="The main subject area")
    focus:  Optional[str]         = Field(default=None, description="The specific aspect within the domain")
    scope:  Optional[str]         = Field(default=None, description="Contextual scope or target audience")


# ── Response variants (discriminated by 'status') ──────────────────────────────


class ClarificationResponse(BaseModel):
    """Agent needs more information before it can resolve the topic."""
    status:   Literal["clarification_needed"] = "clarification_needed"
    question: str                             = Field(..., description="German clarification question")
    options:  List[ClarificationOption]       = Field(..., description="Up to 3 clickable German options")


class TopicResolvedResponse(BaseModel):
    """Topic is specific enough — downstream generators can proceed."""
    status: Literal["topic_resolved"] = "topic_resolved"
    topic:  ResolvedTopic


class TopicNotCoveredResponse(BaseModel):
    """The topic has no meaningful overlap with the ingested textbook content."""
    status:      Literal["topic_not_covered"] = "topic_not_covered"
    message:     str                          = Field(..., description="German explanation of why the topic is not covered")
    suggestions: List[str]                    = Field(default_factory=list, description="Related topics that ARE covered in the textbook")


# ── Union type used as the endpoint response_model ────────────────────────────


ExploreResponse = Annotated[
    Union[ClarificationResponse, TopicResolvedResponse, TopicNotCoveredResponse],
    Field(discriminator="status"),
]
