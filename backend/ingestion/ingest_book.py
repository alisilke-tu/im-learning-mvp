"""
ingest_book.py
--------------
One-time ingestion pipeline for the Information-Management textbook.

Run once to build:
  index/modules.json   – chapter/subchapter module metadata
  index/chunks.json    – text chunks with embeddings pointers
  index/images.json    – image metadata with descriptions
  index/vector.index   – FAISS flat-L2 index (text + image embeddings)

The PDF is NEVER read again after this script completes.

Usage
-----
  python -m backend.ingestion.ingest_book
  # or with an explicit PDF path:
  python -m backend.ingestion.ingest_book --pdf data/book.pdf
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import numpy as np

# Project-internal imports (resolved via PYTHONPATH = repo root)
from backend.ingestion.chunk_text import TextChunk, chunk_module, chunks_to_dict
from backend.ingestion.extract_images import (
    ExtractedImage,
    build_blip_describer,
    extract_images_from_pdf,
    images_to_dict,
)
from backend.rag.embedder import Embedder
from backend.rag.vector_store import VectorStore

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[2]          # repo root
DEFAULT_PDF = ROOT / "data" / "book.pdf"
IMAGE_DIR = ROOT / "images"
INDEX_DIR = ROOT / "index"

MODULES_JSON = INDEX_DIR / "modules.json"
CHUNKS_JSON = INDEX_DIR / "chunks.json"
IMAGES_JSON = INDEX_DIR / "images.json"
VECTOR_INDEX = INDEX_DIR / "vector.index"
METADATA_JSON = INDEX_DIR / "vector_metadata.json"

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ── TOC parsing ───────────────────────────────────────────────────────────────

def _parse_toc(doc: fitz.Document) -> List[Dict[str, Any]]:
    """
    Returns a flat list of TOC entries:
      {"level": int, "title": str, "page": int (1-based)}

    Falls back to a single synthetic entry (the whole document) if the PDF
    has no embedded TOC.
    """
    raw: List[List] = doc.get_toc(simple=False)
    if not raw:
        log.warning("PDF contains no TOC. Treating the entire document as one module.")
        return [{"level": 1, "title": "Full Document", "page": 1}]

    entries = []
    for item in raw:
        level, title, page = item[0], item[1], item[2]
        entries.append({"level": level, "title": title.strip(), "page": max(page, 1)})
    return entries


def _build_page_ranges(
    toc: List[Dict[str, Any]], total_pages: int
) -> List[Dict[str, Any]]:
    """
    Attach an *end_page* to every TOC entry by using the start page of the
    next entry at the same level or higher.
    """
    for i, entry in enumerate(toc):
        end = total_pages  # default: runs to end
        for j in range(i + 1, len(toc)):
            if toc[j]["level"] <= entry["level"]:
                end = toc[j]["page"] - 1
                break
        entry["end_page"] = max(entry["page"], end)
    return toc


def _identify_modules(toc: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Selects subchapter entries (level == 2) as modules.
    Falls back to level-1 entries if no level-2 entries exist.
    """
    level2 = [e for e in toc if e["level"] == 2]
    if level2:
        return level2

    level1 = [e for e in toc if e["level"] == 1]
    log.info("No level-2 TOC entries found; using level-1 entries as modules.")
    return level1


# ── Text extraction ───────────────────────────────────────────────────────────

def _extract_text_for_pages(doc: fitz.Document, start: int, end: int) -> str:
    """
    Concatenates text from pages [start, end] (both 1-based, inclusive).
    """
    parts: List[str] = []
    for page_num in range(start - 1, min(end, len(doc))):
        page: fitz.Page = doc[page_num]
        parts.append(page.get_text("text"))
    return "\n".join(parts)


def _find_parent_chapter(toc: List[Dict], module_entry: Dict) -> str:
    """Returns the title of the nearest level-1 ancestor of *module_entry*."""
    idx = toc.index(module_entry)
    for i in range(idx - 1, -1, -1):
        if toc[i]["level"] == 1:
            return toc[i]["title"]
    return "Unknown Chapter"


# ── Image ↔ chunk linking ─────────────────────────────────────────────────────

def _link_images_to_chunks(
    images: List[ExtractedImage],
    chunks: List[TextChunk],
    modules: List[Dict],
) -> None:
    """
    Mutates each image's *module_id* and each chunk's *image_ids* list by
    matching on overlapping page ranges.
    """
    # Build page → module_id lookup
    page_to_module: Dict[int, str] = {}
    for mod in modules:
        for p in range(mod["start_page"], mod["end_page"] + 1):
            page_to_module[p] = mod["module_id"]

    # Build page → [chunk_id] lookup (a page may contain multiple chunks)
    page_to_chunks: Dict[int, List[str]] = {}
    for chunk in chunks:
        for p in range(chunk.start_page, chunk.end_page + 1):
            page_to_chunks.setdefault(p, []).append(chunk.chunk_id)

    for img in images:
        img.module_id = page_to_module.get(img.page)
        related_chunk_ids = page_to_chunks.get(img.page, [])
        img.chunk_ids = related_chunk_ids

        # Also annotate chunks with this image id
        for cid in related_chunk_ids:
            for chunk in chunks:
                if chunk.chunk_id == cid:
                    if img.image_id not in chunk.image_ids:
                        chunk.image_ids.append(img.image_id)


# ── Embedding helpers ─────────────────────────────────────────────────────────

def _embed_chunks(
    embedder: Embedder,
    chunks: List[TextChunk],
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Returns (matrix, metadata_list) for all text chunks.
    matrix shape: (N, dim)
    """
    texts = [c.text for c in chunks]
    log.info("Embedding %d text chunks…", len(texts))
    vectors = embedder.embed_texts(texts)   # (N, dim)
    metadata = [
        {
            "type": "chunk",
            "id": c.chunk_id,
            "module_id": c.module_id,
            "module_title": c.module_title,
            "chapter_title": c.chapter_title,
            "start_page": c.start_page,
            "end_page": c.end_page,
            "chunk_index": c.chunk_index,
            "image_ids": c.image_ids,
        }
        for c in chunks
    ]
    return vectors, metadata


def _embed_images(
    embedder: Embedder,
    images: List[ExtractedImage],
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Embeds image *descriptions* using the text encoder so they live in the
    same vector space and are retrievable by text queries.
    """
    descriptions = [
        img.description if img.description else img.caption or "image"
        for img in images
    ]
    log.info("Embedding %d image descriptions…", len(descriptions))
    vectors = embedder.embed_texts(descriptions)  # (M, dim)
    metadata = [
        {
            "type": "image",
            "id": img.image_id,
            "page": img.page,
            "file_path": img.file_path,
            "caption": img.caption,
            "description": img.description,
            "module_id": img.module_id,
        }
        for img in images
    ]
    return vectors, metadata


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_ingestion(pdf_path: Path, use_vision: bool = True) -> None:
    """
    Full ingestion pipeline. Idempotent – rerunning overwrites all index files.
    """
    if not pdf_path.exists():
        log.error("PDF not found at %s", pdf_path)
        sys.exit(1)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load PDF ───────────────────────────────────────────────────────────
    log.info("Opening PDF: %s", pdf_path)
    doc: fitz.Document = fitz.open(str(pdf_path))
    total_pages = len(doc)
    log.info("Total pages: %d", total_pages)

    # ── 2. Parse TOC → identify modules ──────────────────────────────────────
    toc = _parse_toc(doc)
    toc = _build_page_ranges(toc, total_pages)
    module_entries = _identify_modules(toc)
    log.info("Identified %d modules", len(module_entries))

    # ── 3. Build module metadata + extract text ───────────────────────────────
    all_chunks: List[TextChunk] = []
    module_records: List[Dict] = []

    for entry in module_entries:
        module_id = str(uuid.uuid4())
        chapter_title = _find_parent_chapter(toc, entry)
        start_page = entry["page"]
        end_page = entry["end_page"]

        raw_text = _extract_text_for_pages(doc, start_page, end_page)
        chunks = chunk_module(
            module_id=module_id,
            module_title=entry["title"],
            chapter_title=chapter_title,
            text=raw_text,
            start_page=start_page,
            end_page=end_page,
        )

        all_chunks.extend(chunks)
        module_records.append(
            {
                "module_id": module_id,
                "title": entry["title"],
                "chapter_title": chapter_title,
                "start_page": start_page,
                "end_page": end_page,
                "toc_level": entry["level"],
                "chunk_ids": [c.chunk_id for c in chunks],
            }
        )

    log.info("Total text chunks: %d", len(all_chunks))

    # ── 4. Close PDF (not needed further for text) ────────────────────────────
    # Keep open for image extraction, then close permanently.

    # ── 5. Extract images ─────────────────────────────────────────────────────
    describe_fn = None
    if use_vision:
        log.info("Loading BLIP vision model for image description…")
        try:
            describe_fn = build_blip_describer(device="cpu")
        except Exception as exc:
            log.warning("Vision model unavailable (%s). Skipping auto-descriptions.", exc)

    log.info("Extracting images from PDF…")
    images = extract_images_from_pdf(
        pdf_path=pdf_path,
        output_dir=IMAGE_DIR,
        describe_fn=describe_fn,
    )
    log.info("Extracted %d images", len(images))

    # Close the PDF – never needed again ──────────────────────────────────────
    doc.close()
    log.info("PDF closed. All subsequent operations use extracted data only.")

    # ── 6. Link images ↔ chunks ───────────────────────────────────────────────
    _link_images_to_chunks(images, all_chunks, module_records)

    # ── 7. Build embeddings ───────────────────────────────────────────────────
    log.info("Initialising text embedder (all-MiniLM-L6-v2)…")
    embedder = Embedder()

    chunk_vectors, chunk_meta = _embed_chunks(embedder, all_chunks)
    image_vectors, image_meta = _embed_images(embedder, images)

    # ── 8. Build FAISS index ──────────────────────────────────────────────────
    log.info("Building FAISS index…")
    all_vectors = np.vstack([chunk_vectors, image_vectors]).astype("float32")
    all_metadata = chunk_meta + image_meta

    store = VectorStore(dim=all_vectors.shape[1])
    store.add(all_vectors, all_metadata)
    store.save(str(VECTOR_INDEX), str(METADATA_JSON))
    log.info("FAISS index saved → %s (%d vectors)", VECTOR_INDEX, len(all_metadata))

    # ── 9. Persist JSON metadata ──────────────────────────────────────────────
    _write_json(MODULES_JSON, module_records)
    _write_json(CHUNKS_JSON, chunks_to_dict(all_chunks))
    _write_json(IMAGES_JSON, images_to_dict(images))

    log.info("Ingestion complete.")
    log.info("  modules : %s", MODULES_JSON)
    log.info("  chunks  : %s", CHUNKS_JSON)
    log.info("  images  : %s", IMAGES_JSON)
    log.info("  index   : %s", VECTOR_INDEX)


# ── Utilities ─────────────────────────────────────────────────────────────────

def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    log.info("Wrote %s", path)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest the IM textbook PDF.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF,
        help="Path to the PDF file (default: data/book.pdf)",
    )
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="Skip BLIP image description generation.",
    )
    args = parser.parse_args()
    run_ingestion(pdf_path=args.pdf, use_vision=not args.no_vision)


if __name__ == "__main__":
    main()
