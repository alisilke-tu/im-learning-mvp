"""
retrieval.py
------------
Orchestrates the end-to-end query pipeline:

  1. Embed the user question with the text encoder.
  2. Query the FAISS vector store for top-k candidates.
  3. Separate results into text chunks and images.
  4. Load full chunk text from chunks.json (prebuilt at ingestion).
  5. Assemble a structured context pack for the LLM.

The PDF is NEVER accessed here.  All data comes from the prebuilt index files.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from backend.rag.embedder import Embedder
from backend.rag.vector_store import VectorStore

log = logging.getLogger(__name__)

# ── Index file paths ──────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = ROOT / "index"

VECTOR_INDEX_PATH = str(INDEX_DIR / "vector.index")
METADATA_PATH = str(INDEX_DIR / "vector_metadata.json")
CHUNKS_PATH = str(INDEX_DIR / "chunks.json")
IMAGES_PATH = str(INDEX_DIR / "images.json")
MODULES_PATH = str(INDEX_DIR / "modules.json")


# ── Singleton loaders (loaded once, reused across requests) ───────────────────

@lru_cache(maxsize=1)
def _load_store() -> VectorStore:
    log.info("Loading FAISS vector store…")
    return VectorStore.load(VECTOR_INDEX_PATH, METADATA_PATH)


@lru_cache(maxsize=1)
def _load_chunks() -> Dict[str, Dict]:
    """Returns a dict keyed by chunk_id."""
    log.info("Loading chunks.json…")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as fh:
        raw: List[Dict] = json.load(fh)
    return {c["chunk_id"]: c for c in raw}


@lru_cache(maxsize=1)
def _load_images() -> Dict[str, Dict]:
    """Returns a dict keyed by image_id."""
    log.info("Loading images.json…")
    with open(IMAGES_PATH, "r", encoding="utf-8") as fh:
        raw: List[Dict] = json.load(fh)
    return {img["image_id"]: img for img in raw}


@lru_cache(maxsize=1)
def _load_modules() -> Dict[str, Dict]:
    """Returns a dict keyed by module_id."""
    log.info("Loading modules.json…")
    with open(MODULES_PATH, "r", encoding="utf-8") as fh:
        raw: List[Dict] = json.load(fh)
    return {m["module_id"]: m for m in raw}


@lru_cache(maxsize=1)
def _load_embedder() -> Embedder:
    log.info("Loading text embedder…")
    return Embedder()


def index_is_available() -> bool:
    """Returns True iff all required index files exist on disk."""
    paths = [VECTOR_INDEX_PATH, METADATA_PATH, CHUNKS_PATH, IMAGES_PATH, MODULES_PATH]
    return all(Path(p).exists() for p in paths)


# ── Context pack structures ───────────────────────────────────────────────────

def _build_chunk_result(meta: Dict, score: float, chunks_db: Dict) -> Dict[str, Any]:
    """Merge FAISS metadata with the full chunk text from chunks.json."""
    chunk_id = meta["id"]
    full = chunks_db.get(chunk_id, {})
    return {
        "type": "chunk",
        "chunk_id": chunk_id,
        "score": round(score, 4),
        "text": full.get("text", ""),
        "module_id": meta.get("module_id", ""),
        "module_title": meta.get("module_title", ""),
        "chapter_title": meta.get("chapter_title", ""),
        "start_page": meta.get("start_page"),
        "end_page": meta.get("end_page"),
        "chunk_index": meta.get("chunk_index"),
        "image_ids": meta.get("image_ids", []),
    }


def _build_image_result(meta: Dict, score: float, images_db: Dict) -> Dict[str, Any]:
    """Merge FAISS metadata with full image record."""
    image_id = meta["id"]
    full = images_db.get(image_id, {})
    return {
        "type": "image",
        "image_id": image_id,
        "score": round(score, 4),
        "page": meta.get("page"),
        "file_path": meta.get("file_path", ""),
        "caption": meta.get("caption", ""),
        "description": meta.get("description", ""),
        "module_id": meta.get("module_id"),
    }


# ── Main retrieval function ───────────────────────────────────────────────────

def retrieve(
    question: str,
    top_k_chunks: int = 5,
    top_k_images: int = 3,
) -> Dict[str, Any]:
    """
    Full retrieval pipeline from a free-text question.

    Parameters
    ----------
    question      : User's natural-language question.
    top_k_chunks  : Number of text chunks to return.
    top_k_images  : Number of image results to return.

    Returns
    -------
    dict with keys:
      ``chunks``        – list of retrieved chunk dicts
      ``images``        – list of retrieved image dicts
      ``used_modules``  – deduplicated list of contributing module metadata
      ``context_text``  – preformatted text context ready for an LLM prompt
    """
    store = _load_store()
    embedder = _load_embedder()
    chunks_db = _load_chunks()
    images_db = _load_images()
    modules_db = _load_modules()

    # ── 1. Embed question ─────────────────────────────────────────────────────
    q_vec: np.ndarray = embedder.embed_query(question)  # shape (1, dim)

    # ── 2. Retrieve chunks ────────────────────────────────────────────────────
    raw_chunks = store.search(q_vec, top_k=top_k_chunks, filter_type="chunk")
    chunk_results = [_build_chunk_result(m, s, chunks_db) for m, s in raw_chunks]

    # ── 3. Retrieve images ────────────────────────────────────────────────────
    raw_images = store.search(q_vec, top_k=top_k_images, filter_type="image")
    image_results = [_build_image_result(m, s, images_db) for m, s in raw_images]

    # ── 4. Also collect images directly linked to retrieved chunks ────────────
    extra_image_ids: List[str] = []
    for cr in chunk_results:
        extra_image_ids.extend(cr.get("image_ids", []))

    linked_image_ids = {r["image_id"] for r in image_results}
    for iid in extra_image_ids:
        if iid not in linked_image_ids and iid in images_db:
            img = images_db[iid]
            image_results.append(
                {
                    "type": "image",
                    "image_id": iid,
                    "score": 0.0,   # linked, not similarity-ranked
                    "page": img.get("page"),
                    "file_path": img.get("file_path", ""),
                    "caption": img.get("caption", ""),
                    "description": img.get("description", ""),
                    "module_id": img.get("module_id"),
                }
            )
            linked_image_ids.add(iid)

    # ── 5. Determine used modules ─────────────────────────────────────────────
    seen_module_ids: set = set()
    used_modules: List[Dict] = []
    for cr in chunk_results:
        mid = cr.get("module_id", "")
        if mid and mid not in seen_module_ids:
            seen_module_ids.add(mid)
            mod = modules_db.get(mid, {})
            used_modules.append(
                {
                    "module_id": mid,
                    "title": mod.get("title", cr.get("module_title", "")),
                    "chapter_title": mod.get("chapter_title", cr.get("chapter_title", "")),
                    "start_page": mod.get("start_page", cr.get("start_page")),
                    "end_page": mod.get("end_page", cr.get("end_page")),
                }
            )

    # ── 6. Build LLM context string ───────────────────────────────────────────
    context_text = _build_context_text(chunk_results, image_results)

    return {
        "chunks": chunk_results,
        "images": image_results,
        "used_modules": used_modules,
        "context_text": context_text,
    }



def retrieve_by_ids(
    module_ids: List[str],
    image_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Fetch textbook content directly by known module and image IDs.
    Used by the Course Generator which already knows the IDs from the learning plan.
    Does not require embedding — no FAISS query needed.
    """
    chunks_db = _load_chunks()
    images_db = _load_images()
    modules_db = _load_modules()

    chunks: List[Dict] = []
    for module_id in module_ids:
        module = modules_db.get(module_id, {})
        for chunk_id in module.get("chunk_ids", []):
            chunk = chunks_db.get(chunk_id)
            if chunk:
                chunks.append(chunk)

    images: List[Dict] = []
    if image_ids:
        for image_id in image_ids:
            img = images_db.get(image_id)
            if img:
                images.append(img)

    context_text = _build_context_text(chunks, images)
    return {"chunks": chunks, "images": images, "context_text": context_text}


def _build_context_text(
    chunks: List[Dict], images: List[Dict]
) -> str:
    """
    Formats retrieved chunks and image descriptions into a single plain-text
    context block suitable for inclusion in an LLM prompt.
    """
    parts: List[str] = []

    for i, c in enumerate(chunks, 1):
        parts.append(
            f"[Passage {i}] "
            f"(Module: {c['module_title']}, "
            f"Chapter: {c['chapter_title']}, "
            f"Pages {c['start_page']}–{c['end_page']})\n"
            f"{c['text']}"
        )

    if images:
        parts.append("\n--- Related Figures ---")
        for img in images:
            desc = img.get("description") or img.get("caption") or "(no description)"
            parts.append(
                f"[Figure page {img.get('page')}] {desc}"
            )

    return "\n\n".join(parts)
