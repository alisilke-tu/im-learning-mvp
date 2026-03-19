"""
modules.py – /modules endpoints
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

log = logging.getLogger(__name__)
router = APIRouter()

ROOT = Path(__file__).resolve().parents[3]
MODULES_PATH = ROOT / "index" / "modules.json"


# ── Response models ───────────────────────────────────────────────────────────

class ModuleSummary(BaseModel):
    module_id: str
    title: str
    chapter_title: str
    start_page: int
    end_page: int
    chunk_count: int


class ModulesResponse(BaseModel):
    total: int
    modules: List[ModuleSummary]


class BuildResponse(BaseModel):
    status: str
    message: str


# ── Helpers ───────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _read_modules() -> List[Dict[str, Any]]:
    if not MODULES_PATH.exists():
        return []
    with open(MODULES_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("/modules", response_model=ModulesResponse, tags=["modules"])
def list_modules() -> ModulesResponse:
    """
    Returns the list of all modules (subchapters) extracted from the textbook.
    Run ``POST /modules/build`` first if this returns an empty list.
    """
    modules = _read_modules()
    summaries = [
        ModuleSummary(
            module_id=m["module_id"],
            title=m["title"],
            chapter_title=m["chapter_title"],
            start_page=m["start_page"],
            end_page=m["end_page"],
            chunk_count=len(m.get("chunk_ids", [])),
        )
        for m in modules
    ]
    return ModulesResponse(total=len(summaries), modules=summaries)


def _run_ingestion_task():
    """Runs the ingestion pipeline in a background thread."""
    try:
        from backend.ingestion.ingest_book import run_ingestion

        pdf_path = ROOT / "data" / "book.pdf"
        log.info("Background ingestion started for %s", pdf_path)
        run_ingestion(pdf_path=pdf_path, use_vision=True)
        # Invalidate cached module list so the next GET /modules is fresh
        _read_modules.cache_clear()
        log.info("Background ingestion finished.")
    except Exception as exc:
        log.exception("Ingestion failed: %s", exc)


@router.post("/modules/build", response_model=BuildResponse, tags=["modules"])
def build_modules(background_tasks: BackgroundTasks) -> BuildResponse:
    """
    Triggers the ingestion pipeline as a background task.
    The PDF must already be present at ``data/book.pdf``.

    Ingestion runs asynchronously – poll ``GET /health`` or
    ``GET /modules`` to check when it completes.
    """
    pdf_path = ROOT / "data" / "book.pdf"
    if not pdf_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"PDF not found at {pdf_path}. "
                   "Upload the book to data/book.pdf before building the index.",
        )
    background_tasks.add_task(_run_ingestion_task)
    return BuildResponse(
        status="accepted",
        message="Ingestion pipeline started in the background. "
                "Check GET /health for index_ready status.",
    )
