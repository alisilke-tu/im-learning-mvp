"""
main.py
-------
FastAPI application entry point for the IM-Learning RAG backend.

Start with:
    uvicorn backend.app.main:app --reload --port 8000

Or from the repo root:
    python -m uvicorn backend.app.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv(override=True)  # .env values always win locally; set override=False in production

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.routes.chat import router as chat_router
from backend.app.routes.health import router as health_router
from backend.app.routes.learning import router as learning_router
from backend.app.routes.modules import router as modules_router
from backend.app.routes.profiles import router as profiles_router
from backend.app.routes.topic import router as topic_router

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
log = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown hooks) ──────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Pre-warm the retrieval singletons on startup so the first request
    doesn't incur the one-time model-loading latency.
    """
    # Initialise the learner profile database (no-op if tables already exist)
    from backend.profiles.db import init_db
    init_db()
    log.info("Learner profile database ready.")

    from backend.rag.retrieval import (
        _load_chunks,
        _load_embedder,
        _load_images,
        _load_modules,
        _load_store,
        index_is_available,
    )

    if index_is_available():
        log.info("Pre-warming retrieval singletons…")
        _load_store()
        _load_chunks()
        _load_images()
        _load_modules()
        _load_embedder()
        log.info("Retrieval singletons ready.")
    else:
        log.warning(
            "Knowledge index not found. "
            "Run POST /modules/build or the ingestion script before querying."
        )
    yield
    log.info("Shutting down.")


# ── App factory ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="IM Learning RAG API",
    description=(
        "Multimodal Retrieval-Augmented Generation backend for the "
        "Information Management textbook.\n\n"
        "Run the ingestion pipeline once (`POST /modules/build`) before "
        "issuing chat queries."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the frontend dev-server (any origin in development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(health_router)
app.include_router(chat_router)
app.include_router(modules_router)
app.include_router(profiles_router)
app.include_router(topic_router)
app.include_router(learning_router)

# Serve extracted textbook images as static files
import os as _os
_images_dir = _os.path.join(_os.path.dirname(__file__), "..", "..", "images")
if _os.path.isdir(_images_dir):
    app.mount("/images", StaticFiles(directory=_images_dir), name="images")
