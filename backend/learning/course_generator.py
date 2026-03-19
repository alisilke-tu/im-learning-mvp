"""
course_generator.py
-------------------
Generates learning content for a single course section on demand.

Integrates three personalisation layers:
  1. Topic Context Anchoring  — uses topic_state (domain/focus/scope) from session
  2. Section History          — avoids repeating already-covered content
  3. Difficulty Feedback      — optional hint to simplify or deepen the section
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
from backend.rag.retrieval import retrieve_by_ids

log = logging.getLogger(__name__)

_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY") or "not-configured",
    base_url="https://api.groq.com/openai/v1",
)
_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


# ── Pydantic models ───────────────────────────────────────────────────────────

SectionType = Literal["concept", "visual", "example", "deep_dive", "quiz", "definition"]
DifficultyHint = Literal["simplify", "deepen"]


class SectionInput(BaseModel):
    id: str
    type: SectionType
    title: str
    module_refs: List[str]
    image_refs: Optional[List[str]] = None


class UnitRequest(BaseModel):
    session_id: str
    section: SectionInput
    difficulty_hint: Optional[DifficultyHint] = None


class ImageContent(BaseModel):
    image_id: str
    caption: Optional[str] = None
    explanation: str


class Interaction(BaseModel):
    type: str
    term: str
    explanation: str


class QuizQuestion(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    explanation: str


class SectionContent(BaseModel):
    text: Optional[str] = None
    bullets: Optional[List[str]] = None
    images: Optional[List[ImageContent]] = None
    interactions: Optional[List[Interaction]] = None
    quiz_questions: Optional[List[QuizQuestion]] = None


class UnitResponse(BaseModel):
    section_id: str
    type: SectionType
    content: SectionContent


# ── Tone/style mapping tables ─────────────────────────────────────────────────

_TONE_MAP: Dict[str, str] = {
    "beginner+overview":     "Verwende einfache Sprache, kurze Saetze und Alltagsanalogien. Kein Fachjargon ohne Erklaerung.",
    "beginner+practical":    "Erklaere Schritt fuer Schritt mit konkreten, einfachen Beispielen. Keine Theorie ohne direkte Anwendung.",
    "beginner+decision":     "Erklaere Vor- und Nachteile sehr vereinfacht. Nutze klare Gegenuberstellungen.",
    "beginner+mastery":      "Baue sehr langsam auf. Beginne mit Definitionen und erklaere jedes Konzept einzeln.",
    "intermediate+overview": "Fokussiere auf die wichtigsten Konzepte. Definitionen nur bei unbekannten Fachbegriffen.",
    "intermediate+practical":"Direkt und handlungsorientiert. 'In der Praxis bedeutet das...' als roter Faden.",
    "intermediate+decision": "Zeige Tradeoffs und Entscheidungskriterien. Verwende Wenn-Dann-Strukturen.",
    "intermediate+mastery":  "Progressiv aufbauen. Verbinde Konzepte explizit miteinander.",
    "advanced+overview":     "Praegnant und dicht. Nur Kernaussagen, keine Basiserklarungen.",
    "advanced+practical":    "Fokus auf Implementierungsdetails und Grenzfaelle.",
    "advanced+decision":     "Analytisch. Tradeoffs mit Begruendung, technische Tiefe.",
    "advanced+mastery":      "Akademisch praezise. Verweise auf Modelle und theoretische Rahmenbedingungen.",
    "expert+overview":       "Maximal komprimiert. Nur nicht-triviale Zusammenhaenge.",
    "expert+practical":      "Edge cases und Anti-patterns. Implementierungsfallen.",
    "expert+decision":       "Theoretische Modelle und formale Entscheidungsrahmen.",
    "expert+mastery":        "Tiefste theoretische Ebene. Bezug auf akademische Konzepte aus dem Lehrbuch.",
}

_SECTION_TYPE_INSTRUCTIONS: Dict[str, str] = {
    "concept":   "Erklaere das Konzept klar und strukturiert in Absaetzen. Nutze 'bullets' fuer Kernpunkte.",
    "visual":    "Kurze Erklaerung (1-2 Saetze), dann starker Fokus auf Bilder. Erklaere jedes Diagramm detailliert im 'images'-Feld.",
    "example":   "Beschreibe ein konkretes Praxisbeispiel aus dem Lehrbuchkontext. Zeige die Anwendung des Konzepts.",
    "deep_dive": "Detaillierte Erklaerung mit tieferen Einblicken. Gehe auf Zusammenhaenge, Ausnahmen und Hintergruende ein.",
    "quiz":      "Generiere KEINE Erklaerung. Generiere ausschliesslich 2-3 Multiple-Choice-Fragen im 'quiz_questions'-Feld. Jede Frage hat 4 Optionen und einen correct_index (0-basiert) mit Begruendung.",
    "definition":"Kurze, praezise Definition in 1-3 Saetzen. Dann optional eine klaerende Abgrenzung.",
}

_DIFFICULTY_INSTRUCTIONS: Dict[str, str] = {
    "simplify": "WICHTIG: Der Lernende fand den bisherigen Inhalt zu schwer. Vereinfache deutlich: kuerzere Saetze, mehr Analogien, weniger Fachbegriffe.",
    "deepen":   "WICHTIG: Der Lernende moechte mehr Tiefe. Gehe weiter ins Detail, fuege Hintergruende hinzu und vermeide vereinfachende Aussagen.",
}


def _get_tone(profile: ResolvedProfileResponse) -> str:
    pk = profile.prior_knowledge.value if profile.prior_knowledge else "intermediate"
    lg = profile.learning_goal.value if profile.learning_goal else "overview"
    return _TONE_MAP.get(f"{pk}+{lg}", "Erklaere klar und strukturiert auf universitaerem Niveau.")


# ── Prompt builder ────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
Du bist ein didaktischer Inhaltsautor fuer eine KI-gestuetzte akademische Lernplattform.
Du generierst Lerninhalte fuer eine einzelne Kurseinheit.

STRENGE REGELN:
- Nutze AUSSCHLIESSLICH den bereitgestellten Lehrbuchinhalt als Quelle.
- Erfinde KEINE Informationen. Halluziniere NICHT.
- Fuege kein Wissen ein, das nicht im Kontext steht.
- Antworte NUR mit validem JSON. Kein Markdown, kein erlaeunternder Text, keine Code-Fences.
"""


def _build_user_prompt(
    section: SectionInput,
    context_text: str,
    image_list: List[Dict],
    profile: ResolvedProfileResponse,
    topic_state: Optional[Dict[str, Any]],
    section_history: List[Dict[str, str]],
    difficulty_hint: Optional[str],
) -> str:
    tone = _get_tone(profile)
    type_instruction = _SECTION_TYPE_INSTRUCTIONS.get(section.type, "")

    # 1. Topic context anchoring
    topic_context = ""
    if topic_state:
        parts = []
        if topic_state.get("domain"):
            parts.append(f"Domaene: {topic_state['domain']}")
        if topic_state.get("focus"):
            parts.append(f"Fokus: {topic_state['focus']}")
        if topic_state.get("scope"):
            parts.append(f"Spezifischer Kontext des Lernenden: {topic_state['scope']}")
        if parts:
            topic_context = "KONTEXT DES LERNENDEN:\n  " + "\n  ".join(parts)

    # 2. Section history continuity
    history_note = ""
    if section_history:
        covered = ", ".join(f'"{s["title"]}"' for s in section_history)
        history_note = (
            f"BEREITS ABGEDECKTE SECTIONS (nicht wiederholen, darauf aufbauen):\n  {covered}"
        )

    # 3. Difficulty feedback
    difficulty_note = _DIFFICULTY_INSTRUCTIONS.get(difficulty_hint or "", "")

    # Image hints for the LLM
    image_hint = ""
    if image_list:
        image_hint = "VERFUEGBARE BILDER:\n" + "\n".join(
            f'  image_id: "{img.get("image_id", img.get("id", "?"))}" | '
            f'caption: "{img.get("caption", "")}" | '
            f'description: "{img.get("description", "")}"'
            for img in image_list
        )

    return f"""\
AUFGABE: Generiere Lerninhalt fuer folgende Kurseinheit.

SECTION:
  id: {section.id}
  type: {section.type}
  title: {section.title}

{topic_context}

LERNERPROFIL:
  Vorwissen: {profile.prior_knowledge.value if profile.prior_knowledge else "unbekannt"}
  Lernziel: {profile.learning_goal.value if profile.learning_goal else "unbekannt"}
  Lernmodus: {profile.learning_mode.value if profile.learning_mode else "unbekannt"}
  Zeitbudget: {profile.time_budget.value if profile.time_budget else "unbekannt"}

KOMMUNIKATIONSSTIL: {tone}

{difficulty_note}

VERHALTEN FUER DIESEN SECTION-TYP ({section.type.upper()}):
{type_instruction}

{history_note}

{image_hint}

LEHRBUCHINHALT (ausschliesslich diese Quelle verwenden):
{context_text}

OUTPUT SCHEMA (exakt dieses JSON zurueckgeben, nichts anderes):
{{
  "section_id": "{section.id}",
  "type": "{section.type}",
  "content": {{
    "text": "... oder null",
    "bullets": ["...", "..."],
    "images": [
      {{"image_id": "...", "caption": "...", "explanation": "..."}}
    ],
    "interactions": [
      {{"type": "definition", "term": "...", "explanation": "..."}}
    ],
    "quiz_questions": [
      {{
        "question": "...",
        "options": ["A", "B", "C", "D"],
        "correct_index": 0,
        "explanation": "..."
      }}
    ]
  }}
}}

Felder die nicht benoetigt werden: auf null setzen.
Gib NUR das JSON-Objekt zurueck. Kein Markdown, keine Erlaeuterungen.
"""


# ── Main generator ────────────────────────────────────────────────────────────

def generate_unit(
    section: SectionInput,
    profile: ResolvedProfileResponse,
    topic_state: Optional[Dict[str, Any]],
    section_history: List[Dict[str, str]],
    difficulty_hint: Optional[str] = None,
) -> UnitResponse:
    """Generate content for a single course section."""
    results = retrieve_by_ids(
        module_ids=section.module_refs,
        image_ids=section.image_refs,
    )

    context_text: str = results.get("context_text", "(no content retrieved)")
    # Groq context window: ~6000 chars of context keeps total prompt well under 8k tokens
    _MAX_CONTEXT_CHARS = 6000
    if len(context_text) > _MAX_CONTEXT_CHARS:
        context_text = context_text[:_MAX_CONTEXT_CHARS] + "\n...[truncated]"
    image_list: List[Dict] = results.get("images", [])

    user_prompt = _build_user_prompt(
        section=section,
        context_text=context_text,
        image_list=image_list,
        profile=profile,
        topic_state=topic_state,
        section_history=section_history,
        difficulty_hint=difficulty_hint,
    )

    log.info(
        "Generating unit: section_id=%s type=%s history_len=%d topic_scope=%s",
        section.id,
        section.type,
        len(section_history),
        topic_state.get("scope") if topic_state else "none",
    )

    response = _client.chat.completions.create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=2048,
    )

    raw = response.choices[0].message.content.strip()
    log.debug("LLM raw response: %s", raw[:300])

    # Strip markdown code fences
    if "```" in raw:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
        if match:
            raw = match.group(1).strip()

    if not raw.startswith("{"):
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            raw = match.group(0)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        log.error("LLM returned invalid JSON: %s", raw[:500])
        raise ValueError(f"LLM returned invalid JSON: {exc}") from exc

    return UnitResponse(**data)
