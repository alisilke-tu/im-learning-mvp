"""
learning_plan_generator.py
--------------------------
Generates a structured learning plan (course outline) for a resolved topic,
adapted to the learner's profile dimensions.

Does NOT generate content — only structure.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Literal, Optional

from openai import OpenAI
from pydantic import BaseModel

from backend.profiles.models import (
    LearningGoal,
    LearningMode,
    PriorKnowledge,
    ResolvedProfileResponse,
    TimeBudget,
)
from backend.rag.retrieval import retrieve

log = logging.getLogger(__name__)

_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY") or "not-configured",
    base_url="https://api.groq.com/openai/v1",
)
_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


# ── Pydantic models ───────────────────────────────────────────────────────────

SectionType = Literal["concept", "visual", "example", "deep_dive", "quiz", "definition"]


class ResolvedTopic(BaseModel):
    domain: str
    focus: str


class PlanSection(BaseModel):
    id: str
    type: SectionType
    title: str
    module_refs: List[str]
    image_refs: Optional[List[str]] = None
    estimated_time: int  # minutes


class LearningPlanRequest(BaseModel):
    session_id: str
    topic: ResolvedTopic


class LearningPlanResponse(BaseModel):
    course_title: str
    learning_goal: str
    sections: List[PlanSection]


# ── Didactic mapping tables ───────────────────────────────────────────────────

_SECTION_COUNT: Dict[Optional[str], int] = {
    TimeBudget.micro.value:  3,
    TimeBudget.short.value:  5,
    TimeBudget.medium.value: 8,
    TimeBudget.deep.value:  12,
    None: 6,
}

_DEPTH_HINT: Dict[Optional[str], str] = {
    PriorKnowledge.beginner.value:
        "Include definitions and step-by-step explanations. Assume no prior knowledge.",
    PriorKnowledge.intermediate.value:
        "Skip basic definitions. Focus on concepts and how they relate.",
    PriorKnowledge.advanced.value:
        "Focus on relationships, edge cases, and deeper mechanisms.",
    PriorKnowledge.expert.value:
        "Focus on theoretical models and tradeoffs. Skip all introductory material.",
    None: "Use a balanced depth appropriate for a university student.",
}

_STRUCTURE_HINT: Dict[Optional[str], str] = {
    LearningGoal.overview.value:
        "Use a broad, flat structure. Cover many topics briefly. Avoid deep_dive sections.",
    LearningGoal.practical.value:
        "Emphasize 'example' sections and case studies over theory.",
    LearningGoal.decision.value:
        "Emphasize tradeoffs, risks, and decision criteria. Include comparison-style sections.",
    LearningGoal.mastery.value:
        "Use a deep, progressive structure. Build from concepts to deep_dives. End with a quiz.",
    None: "Use a standard progressive learning structure.",
}

_MODE_HINT: Dict[Optional[str], str] = {
    LearningMode.reading.value:
        "Prefer 'concept' and 'deep_dive' section types. Use minimal 'visual' sections.",
    LearningMode.visual.value:
        "Include at least 1-2 'visual' sections with image_refs where available.",
    LearningMode.interactive.value:
        "Include a 'quiz' section after every 3-4 content sections.",
    LearningMode.examples.value:
        "Prefer 'example' section types. Anchor content in real-world scenarios.",
    None: "Use a balanced mix of section types.",
}


def _build_didactic_controls(profile: ResolvedProfileResponse) -> Dict[str, Any]:
    return {
        "num_sections": _SECTION_COUNT.get(
            profile.time_budget.value if profile.time_budget else None,
            _SECTION_COUNT[None],
        ),
        "depth_hint": _DEPTH_HINT.get(
            profile.prior_knowledge.value if profile.prior_knowledge else None,
            _DEPTH_HINT[None],
        ),
        "structure_hint": _STRUCTURE_HINT.get(
            profile.learning_goal.value if profile.learning_goal else None,
            _STRUCTURE_HINT[None],
        ),
        "mode_hint": _MODE_HINT.get(
            profile.learning_mode.value if profile.learning_mode else None,
            _MODE_HINT[None],
        ),
    }


# ── LLM prompt ────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a didactic curriculum designer for an AI-powered academic learning platform.
Your task is to generate a structured learning plan (course outline) for a given topic.

RULES:
- Do NOT generate explanations, summaries, or learning content.
- Only generate a course STRUCTURE (titles, types, module references, time estimates).
- Sections must follow a logical learning progression.
- Only use module_ids from the provided list.
- Return ONLY valid JSON. No markdown, no extra text, no code fences.
"""


def _build_user_prompt(
    topic: ResolvedTopic,
    controls: Dict[str, Any],
    used_modules: List[Dict],
    image_results: List[Dict],
) -> str:
    modules_text = "\n".join(
        f'- module_id: "{m["module_id"]}" | title: "{m["title"]}" | chapter: "{m["chapter_title"]}"'
        for m in used_modules
    )
    if not modules_text:
        modules_text = "(no modules retrieved)"

    image_ids = [img["image_id"] for img in image_results if img.get("image_id")]
    image_text = ", ".join(f'"{i}"' for i in image_ids) if image_ids else "none"

    return f"""\
TOPIC:
  domain: {topic.domain}
  focus: {topic.focus}

DIDACTIC CONTROLS:
  number_of_sections: {controls["num_sections"]}
  depth: {controls["depth_hint"]}
  structure: {controls["structure_hint"]}
  preferred_format: {controls["mode_hint"]}

AVAILABLE MODULES (only use these module_ids in module_refs):
{modules_text}

AVAILABLE IMAGE IDS (use in image_refs for 'visual' sections only):
{image_text}

OUTPUT SCHEMA — return exactly this JSON structure, nothing else:
{{
  "course_title": "...",
  "learning_goal": "... (one sentence)",
  "sections": [
    {{
      "id": "s1",
      "type": "concept" | "visual" | "example" | "deep_dive" | "quiz" | "definition",
      "title": "...",
      "module_refs": ["module_id_1"],
      "image_refs": ["image_id_1"] or null,
      "estimated_time": 5
    }}
  ]
}}

Generate exactly {controls["num_sections"]} sections. Return only the JSON object.
"""


# ── Main generator ────────────────────────────────────────────────────────────

def generate_learning_plan(
    topic: ResolvedTopic,
    profile: ResolvedProfileResponse,
) -> LearningPlanResponse:
    """Generate a structured learning plan for the given topic and learner profile."""
    query = f"{topic.domain} {topic.focus}"
    results = retrieve(question=query, top_k_chunks=10, top_k_images=5)

    used_modules: List[Dict] = results.get("used_modules", [])
    image_results: List[Dict] = results.get("images", [])

    controls = _build_didactic_controls(profile)
    user_prompt = _build_user_prompt(topic, controls, used_modules, image_results)

    log.info(
        "Generating learning plan: domain=%s focus=%s sections=%d modules=%d",
        topic.domain,
        topic.focus,
        controls["num_sections"],
        len(used_modules),
    )

    response = _client.chat.completions.create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=2048,
    )

    raw = response.choices[0].message.content.strip()
    log.debug("LLM raw response: %s", raw[:300])

    # Extract JSON from markdown code fences if present
    if "```" in raw:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
        if match:
            raw = match.group(1).strip()

    # Fallback: find the outermost JSON object
    if not raw.startswith("{"):
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            raw = match.group(0)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        log.error("LLM returned invalid JSON: %s", raw[:500])
        raise ValueError(f"LLM returned invalid JSON: {exc}") from exc

    return LearningPlanResponse(**data)
