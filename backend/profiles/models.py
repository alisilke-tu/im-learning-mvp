"""
models.py
---------
Pydantic v2 schemas and enums for the learner profile system.

Two-level profile architecture:
  - UserResponse          → persisted in SQLite (across restarts)
  - ProfileResponse       → persistent didactic preferences per user
  - SessionResponse       → ephemeral per-topic preferences (in-memory, 24 h TTL)
  - ResolvedProfileResponse → effective merged profile used by downstream generators
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ── Enums ─────────────────────────────────────────────────────────────────────


class LearningGoal(str, Enum):
    """What the learner wants to achieve with the content."""
    overview  = "overview"   # broad concept summary
    practical = "practical"  # examples and applications
    decision  = "decision"   # tradeoffs and risks
    mastery   = "mastery"    # deep conceptual understanding


class PriorKnowledge(str, Enum):
    """The learner's existing knowledge level."""
    beginner     = "beginner"      # include definitions and examples
    intermediate = "intermediate"  # fewer definitions
    advanced     = "advanced"      # focus on relationships
    expert       = "expert"        # focus on theoretical models


class LearningMode(str, Enum):
    """How the learner prefers to consume content."""
    reading     = "reading"      # text-focused
    visual      = "visual"       # diagrams and images
    interactive = "interactive"  # quizzes and reflection
    examples    = "examples"     # case studies


class TimeBudget(str, Enum):
    """How much time the learner has available."""
    micro  = "micro"   # 5–10 minutes
    short  = "short"   # 15–30 minutes
    medium = "medium"  # 45–60 minutes
    deep   = "deep"    # full deep-dive learning path


# ── Shared base ───────────────────────────────────────────────────────────────


class LearnerDimensions(BaseModel):
    """
    The four didactic dimensions shared across persistent profile and sessions.
    All fields are optional so callers can set only the dimensions they know.
    """
    learning_goal:    Optional[LearningGoal]    = Field(default=None, description="Desired learning outcome")
    prior_knowledge:  Optional[PriorKnowledge]  = Field(default=None, description="Current knowledge level")
    learning_mode:    Optional[LearningMode]    = Field(default=None, description="Preferred content format")
    time_budget:      Optional[TimeBudget]      = Field(default=None, description="Time available for learning")


# ── User schemas ──────────────────────────────────────────────────────────────


class UserCreate(BaseModel):
    """Request body for creating a new user."""
    display_name: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional human-readable name",
    )


class UserResponse(BaseModel):
    """Persistent user record returned by the API."""
    user_id:      str
    display_name: Optional[str]
    created_at:   datetime
    updated_at:   datetime


# ── Persistent profile schemas ────────────────────────────────────────────────


class ProfileUpsertRequest(LearnerDimensions):
    """Request body for creating or updating a user's persistent profile."""
    pass


class ProfileResponse(LearnerDimensions):
    """Persistent didactic profile for a user, stored in SQLite."""
    user_id:    str
    updated_at: datetime


# ── Session schemas ───────────────────────────────────────────────────────────


class SessionCreateRequest(BaseModel):
    """
    Request body for creating a new learning session.
    Inheriting LearnerDimensions is intentionally avoided here to keep the
    schema unambiguous in OpenAPI docs — the four fields are re-declared.
    """
    topic:           Optional[str]           = Field(default=None, max_length=256, description="Topic or subject for this session")
    learning_goal:   Optional[LearningGoal]  = Field(default=None)
    prior_knowledge: Optional[PriorKnowledge]= Field(default=None)
    learning_mode:   Optional[LearningMode]  = Field(default=None)
    time_budget:     Optional[TimeBudget]    = Field(default=None)


class SessionUpdateRequest(LearnerDimensions):
    """Request body for updating dimension values or topic within a session."""
    topic: Optional[str] = Field(default=None, max_length=256, description="Update the session topic")


class SessionResponse(LearnerDimensions):
    """In-memory learning session returned by the API."""
    session_id:  str
    user_id:     str
    topic:       Optional[str]
    created_at:  datetime
    expires_at:  datetime


# ── Resolved / merged profile schema ─────────────────────────────────────────

# Source tags tell consumers which layer each value came from.
_SourceTag = Literal["session", "profile", "unset"]


class ResolvedProfileResponse(BaseModel):
    """
    The effective merged learner profile.

    Session-level dimensions override the persistent profile.
    Each dimension includes a ``source_*`` field that records
    where the value came from: ``"session"``, ``"profile"``, or ``"unset"``.
    """
    # Effective values (None when unset at both levels)
    learning_goal:   Optional[LearningGoal]   = None
    prior_knowledge: Optional[PriorKnowledge] = None
    learning_mode:   Optional[LearningMode]   = None
    time_budget:     Optional[TimeBudget]     = None

    # Source attribution
    source_learning_goal:   _SourceTag = "unset"
    source_prior_knowledge: _SourceTag = "unset"
    source_learning_mode:   _SourceTag = "unset"
    source_time_budget:     _SourceTag = "unset"
