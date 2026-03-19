"""
chat.py – POST /chat endpoint
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

from backend.rag.retrieval import index_is_available, retrieve

log = logging.getLogger(__name__)
router = APIRouter()

_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="User question")
    top_k_chunks: int = Field(default=5, ge=1, le=20, description="Number of text chunks to retrieve")
    top_k_images: int = Field(default=3, ge=0, le=10, description="Number of image results to retrieve")
    # Forward-compatible hook: attach a learning session so downstream generators
    # can use the resolved learner profile.  Not yet consumed by the RAG pipeline.
    session_id: Optional[str] = Field(default=None, description="Learning session ID for future adaptive RAG formatting")


class ModuleRef(BaseModel):
    module_id: str
    title: str
    chapter_title: str
    start_page: Optional[int]
    end_page: Optional[int]


class ImageRef(BaseModel):
    image_id: str
    page: Optional[int]
    file_path: str
    caption: str
    description: str
    score: float


class ChunkRef(BaseModel):
    chunk_id: str
    module_title: str
    chapter_title: str
    start_page: Optional[int]
    end_page: Optional[int]
    score: float
    text_preview: str


class ChatResponse(BaseModel):
    answer: str
    rewritten_query: str
    used_modules: List[ModuleRef]
    related_images: List[ImageRef]
    chunks_used: List[ChunkRef]


# ── Agent prompts ─────────────────────────────────────────────────────────────

_REWRITER_PROMPT = """\
You are a search query optimizer for an educational RAG system backed by a textbook.
Rewrite the student's question into a precise, self-contained search query that will
retrieve the most relevant textbook passages from a vector database.
Return ONLY the rewritten query — no explanation, no punctuation wrapping."""

_GENERATOR_PROMPT = """\
You are a helpful tutor. Answer the student's question using ONLY the information
in the provided context. Be concise, clear, and accurate.
If the context does not contain enough information to answer, say so honestly."""

_VERIFIER_PROMPT = """\
You are a fact-checking assistant for an educational platform.
You will receive:
  1. Source context (textbook passages)
  2. The student's original question
  3. A draft answer

Your task:
- If the draft answer is accurate and fully supported by the context, respond with:
  VERIFIED: <the answer, unchanged>
- If the draft contains anything not found in the context, is misleading, or misses
  something important, respond with:
  CORRECTED: <an improved answer that stays strictly within the context>

Never add information beyond what appears in the context."""


# ── Agents ────────────────────────────────────────────────────────────────────

def _agent_rewrite_query(question: str) -> str:
    """Agent 1: Turns a raw student question into an optimised retrieval query."""
    response = _client.chat.completions.create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": _REWRITER_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
        max_tokens=128,
    )
    return response.choices[0].message.content.strip()


def _agent_generate(question: str, context_text: str) -> str:
    """Agent 2: Produces a draft answer grounded in the retrieved context."""
    response = _client.chat.completions.create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": _GENERATOR_PROMPT},
            {"role": "user", "content": (
                f"Context:\n{context_text}\n\n"
                f"Question: {question}"
            )},
        ],
        temperature=0.3,
        max_tokens=1024,
    )
    return response.choices[0].message.content.strip()


def _agent_verify(question: str, context_text: str, draft: str) -> str:
    """Agent 3: Verifies the draft answer against the source context."""
    response = _client.chat.completions.create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": _VERIFIER_PROMPT},
            {"role": "user", "content": (
                f"Context:\n{context_text}\n\n"
                f"Question: {question}\n\n"
                f"Draft answer:\n{draft}"
            )},
        ],
        temperature=0.0,
        max_tokens=1024,
    )
    raw = response.choices[0].message.content.strip()
    for prefix in ("VERIFIED:", "CORRECTED:"):
        if raw.startswith(prefix):
            return raw[len(prefix):].strip()
    return raw  # fallback: return as-is if prefix is missing


# ── Route ─────────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(request: ChatRequest) -> ChatResponse:
    """
    Main question-answering endpoint.

    Pipeline:
      1. Agent 1 rewrites the raw question into an optimised retrieval query.
      2. The improved query is embedded and used to retrieve chunks + images.
      3. Agent 2 generates a draft answer from the retrieved context.
      4. Agent 3 verifies / corrects the draft before returning it.
    """
    if not index_is_available():
        raise HTTPException(
            status_code=503,
            detail=(
                "Knowledge index not found. "
                "Run POST /modules/build or the ingestion script first."
            ),
        )

    # ── Agent 1: rewrite query ────────────────────────────────────────────────
    try:
        rewritten_query = _agent_rewrite_query(request.question)
        log.info("Query rewritten: %r → %r", request.question, rewritten_query)
    except Exception as exc:
        log.warning("Query rewriter failed (%s); falling back to original.", exc)
        rewritten_query = request.question  # graceful fallback

    # ── Retrieval (uses the improved query) ───────────────────────────────────
    try:
        result: Dict[str, Any] = retrieve(
            question=rewritten_query,
            top_k_chunks=request.top_k_chunks,
            top_k_images=request.top_k_images,
        )
    except Exception as exc:
        log.exception("Retrieval failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}") from exc

    context_text: str = result["context_text"]

    if not context_text.strip():
        return ChatResponse(
            answer=(
                "No relevant content was found in the knowledge base for your question. "
                "Please ensure the ingestion pipeline has been run."
            ),
            rewritten_query=rewritten_query,
            used_modules=[],
            related_images=[],
            chunks_used=[],
        )

    # ── Agent 2: generate draft ───────────────────────────────────────────────
    try:
        draft = _agent_generate(request.question, context_text)
    except Exception as exc:
        log.exception("Generator failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"LLM generation error: {exc}") from exc

    # ── Agent 3: verify ───────────────────────────────────────────────────────
    try:
        answer = _agent_verify(request.question, context_text, draft)
    except Exception as exc:
        log.warning("Verifier failed (%s); returning unverified draft.", exc)
        answer = draft  # graceful fallback: return draft if verifier fails

    # ── Assemble response ─────────────────────────────────────────────────────
    used_modules = [
        ModuleRef(
            module_id=m["module_id"],
            title=m["title"],
            chapter_title=m["chapter_title"],
            start_page=m.get("start_page"),
            end_page=m.get("end_page"),
        )
        for m in result["used_modules"]
    ]

    related_images = [
        ImageRef(
            image_id=img["image_id"],
            page=img.get("page"),
            file_path=img.get("file_path", ""),
            caption=img.get("caption", ""),
            description=img.get("description", ""),
            score=img.get("score", 0.0),
        )
        for img in result["images"]
    ]

    chunks_used = [
        ChunkRef(
            chunk_id=c["chunk_id"],
            module_title=c.get("module_title", ""),
            chapter_title=c.get("chapter_title", ""),
            start_page=c.get("start_page"),
            end_page=c.get("end_page"),
            score=c.get("score", 0.0),
            text_preview=c.get("text", "")[:200],
        )
        for c in result["chunks"]
    ]

    return ChatResponse(
        answer=answer,
        rewritten_query=rewritten_query,
        used_modules=used_modules,
        related_images=related_images,
        chunks_used=chunks_used,
    )
