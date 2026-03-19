"""
agent.py
--------
Topic Explorer Agent — LLM-powered clarification dialogue engine.

The agent evaluates whether a user's learning topic is specific enough
to generate a learning course and, if not, asks up to two targeted
clarification questions (in German) to narrow it down.

Architecture
------------
  TopicExplorerAgent
    ├── explore(message, topic_state, module_titles)
    │     ├── _build_prompt(...)
    │     ├── _call_llm(prompt) → raw JSON dict
    │     └── returns (action, updated_state, payload)
    └── (stateless — all state is passed in and returned)

The agent is instantiated once at module level and shared across requests.
"""

from __future__ import annotations

import json
import logging
import os
from copy import deepcopy
from typing import Any, Dict, List, Tuple

from openai import OpenAI

from backend.topic_explorer.models import TopicState, initial_topic_state

log = logging.getLogger(__name__)

# ── Module-level LLM client (same pattern as chat.py) ─────────────────────────

_client = OpenAI(
    # Fall back to a placeholder string so the module can be imported safely
    # even before load_dotenv() runs (e.g. in tests).  The real key is always
    # present at request time because main.py calls load_dotenv() on startup.
    api_key=os.getenv("GROQ_API_KEY") or "not-configured",
    base_url="https://api.groq.com/openai/v1",
)
_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── System prompt ──────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
Du bist ein intelligenter Lernassistent für eine akademische Lernplattform.
Deine Aufgabe ist es, das Lernthema eines Nutzers zu präzisieren, bevor ein Lernkurs generiert wird.

Du erhältst:
1. Die Nutzernachricht (das gewünschte Thema oder eine Antwort auf eine vorige Frage)
2. Den aktuellen Themenzustand (bereits bekannte Infos: domain, focus, scope)
3. Eine Liste verfügbarer Lehrbuchmodule (das sind die Themen, die das Lehrbuch abdeckt)
4. Ein Flag "force_resolve" — wenn true, MUSST du das Thema sofort auflösen

ENTSCHEIDUNGSREGELN:
- Wenn force_resolve=true: Gib immer action="resolve" zurück, basierend auf dem bisherigen Kontext.
- Wenn das Thema KEINEN thematischen Bezug zu den verfügbaren Modulen hat: Gib action="not_covered" zurück.
- Wenn das Thema klar und spezifisch genug für einen Lernkurs ist: Gib action="resolve" zurück.
- Wenn das Thema zu breit ist und mehr Kontext fehlt: Gib action="clarify" zurück.

AUSGABEFORMAT (immer valides JSON, keine Erklärungen außerhalb):
{
  "action": "clarify" | "resolve" | "not_covered",

  // Nur bei action="resolve" oder "clarify" (dann Teilergebnisse aus bisherigem Zustand):
  "domain": "<Themenbereich, z. B. 'Data Governance'>",
  "focus":  "<Schwerpunkt, z. B. 'organisatorische Rollen'>",
  "scope":  "<Kontext, z. B. 'mittelständische Unternehmen'>",

  // Nur bei action="clarify":
  "question": "<Eine präzise Rückfrage auf Deutsch>",
  "options": [
    {"label": "<kurzer deutscher Button-Text>", "value": "<maschinenlesbarer Schlüssel>"},
    {"label": "...", "value": "..."}
  ],

  // Nur bei action="not_covered":
  "not_covered_message": "<Deutsche Erklärung, warum das Thema nicht im Lehrbuch enthalten ist>",
  "suggestions": ["<verwandtes Thema 1>", "<verwandtes Thema 2>"]
}

REGELN FÜR RÜCKFRAGEN:
- Stelle genau EINE Rückfrage auf Deutsch.
- Generiere 2–3 kurze optionale Antworten als klickbare Buttons.
- Orientiere dich bei den Optionen an den Titeln der verfügbaren Lehrbuchmodule.
- Die Optionen müssen konkret sein und das Thema eingrenzen.

WICHTIG: Antworte NUR mit dem JSON-Objekt. Keine Einleitung, kein Kommentar, kein Markdown."""

# ── Agent class ────────────────────────────────────────────────────────────────


class TopicExplorerAgent:
    """
    Stateless agent that drives the topic clarification dialogue.

    All session state is passed in via ``topic_state`` and returned as
    ``updated_topic_state`` — the agent itself holds no mutable state.
    """

    def __init__(self, client: OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    # ── Public entry point ─────────────────────────────────────────────────────

    def explore(
        self,
        message: str,
        topic_state: Dict[str, Any],
        module_titles: List[str],
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        """
        Run one turn of the topic exploration dialogue.

        Parameters
        ----------
        message       : The user's latest input (topic description or option value).
        topic_state   : Current TopicState dict from the session.
        module_titles : List of textbook module titles from the FAISS retrieval result.

        Returns
        -------
        (action, updated_topic_state, payload)
          action              — "clarify" | "resolve" | "not_covered"
          updated_topic_state — new TopicState with incremented counters / resolved fields
          payload             — raw LLM JSON dict (used by the route to build the response)
        """
        state = deepcopy(topic_state)
        force_resolve = state.get("clarification_count", 0) >= 2

        prompt = self._build_prompt(
            message=message,
            topic_state=state,
            module_titles=module_titles,
            force_resolve=force_resolve,
        )

        try:
            llm_result = self._call_llm(prompt)
        except Exception as exc:
            log.error("TopicExplorerAgent LLM call failed: %s", exc)
            # Graceful fallback: resolve with whatever we know
            llm_result = {
                "action": "resolve",
                "domain": state.get("domain") or message,
                "focus": state.get("focus"),
                "scope": state.get("scope"),
            }

        action: str = llm_result.get("action", "resolve")

        # ── Update topic state based on LLM output ──────────────────────────
        if action == "clarify":
            state["clarification_count"] = state.get("clarification_count", 0) + 1
            # Persist any domain the LLM already inferred
            if llm_result.get("domain"):
                state["domain"] = llm_result["domain"]
        elif action == "resolve":
            state["domain"] = llm_result.get("domain") or state.get("domain") or message
            state["focus"]  = llm_result.get("focus")  or state.get("focus")
            state["scope"]  = llm_result.get("scope")  or state.get("scope")
            state["resolved"] = True
        elif action == "not_covered":
            # Leave state as-is; the session can be reused with a new topic
            state["resolved"] = False

        log.info(
            "TopicExplorer: action=%s domain=%r focus=%r clarification_count=%s",
            action,
            state.get("domain"),
            state.get("focus"),
            state.get("clarification_count"),
        )

        return action, state, llm_result

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _build_prompt(
        self,
        message: str,
        topic_state: Dict[str, Any],
        module_titles: List[str],
        force_resolve: bool,
    ) -> str:
        """Assemble the user-turn content for the LLM."""
        state_summary_parts = []
        if topic_state.get("domain"):
            state_summary_parts.append(f"Bisheriger Themenbereich: {topic_state['domain']}")
        if topic_state.get("focus"):
            state_summary_parts.append(f"Bisheriger Fokus: {topic_state['focus']}")
        if topic_state.get("scope"):
            state_summary_parts.append(f"Bisheriger Kontext: {topic_state['scope']}")

        state_summary = (
            "\n".join(state_summary_parts)
            if state_summary_parts
            else "Noch kein Themenzustand vorhanden."
        )

        modules_text = (
            "\n".join(f"  - {title}" for title in module_titles)
            if module_titles
            else "  (keine Module verfügbar)"
        )

        return (
            f"Nutzernachricht: {message}\n\n"
            f"Aktueller Themenzustand:\n{state_summary}\n\n"
            f"Verfügbare Lehrbuchmodule (Retrieval-Ergebnis):\n{modules_text}\n\n"
            f"force_resolve: {str(force_resolve).lower()}"
        )

    def _call_llm(self, user_prompt: str) -> Dict[str, Any]:
        """Call the LLM and parse the JSON response."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=512,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content.strip()
        return json.loads(raw)


# ── Module-level singleton ─────────────────────────────────────────────────────

_agent = TopicExplorerAgent(client=_client, model=_MODEL)


def get_topic_explorer_agent() -> TopicExplorerAgent:
    """Return the shared TopicExplorerAgent singleton."""
    return _agent
