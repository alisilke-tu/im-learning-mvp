"""
chunk_text.py
-------------
Splits extracted module text into overlapping word-based chunks for
embedding and retrieval. Targets 300–500 words per chunk with a small
overlap to preserve context across boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import re
import uuid


# ── Constants ────────────────────────────────────────────────────────────────

CHUNK_SIZE_WORDS: int = 400   # target chunk size in words
CHUNK_OVERLAP_WORDS: int = 50  # words shared between consecutive chunks
MIN_CHUNK_WORDS: int = 30      # discard chunks shorter than this


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class TextChunk:
    chunk_id: str
    module_id: str
    module_title: str
    chapter_title: str
    text: str
    word_count: int
    start_page: int
    end_page: int
    chunk_index: int          # sequential index within the module
    image_ids: List[str] = field(default_factory=list)  # linked image IDs


# ── Internal helpers ──────────────────────────────────────────────────────────

def _tokenise(text: str) -> List[str]:
    """Split text into a flat list of whitespace-separated tokens (words)."""
    return text.split()


def _clean_text(text: str) -> str:
    """Normalise whitespace and strip trailing/leading blank lines."""
    # collapse multiple blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)
    # collapse multiple spaces/tabs into single space
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_module(
    module_id: str,
    module_title: str,
    chapter_title: str,
    text: str,
    start_page: int,
    end_page: int,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> List[TextChunk]:
    """
    Splits *text* into overlapping word-based chunks.

    Parameters
    ----------
    module_id      : Unique identifier for the source module.
    module_title   : Human-readable module/subchapter title.
    chapter_title  : Parent chapter title.
    text           : Full text of the module.
    start_page     : First PDF page this module spans.
    end_page       : Last PDF page this module spans.
    chunk_size     : Target number of words per chunk.
    overlap        : Number of words to repeat at the start of the next chunk.

    Returns
    -------
    List[TextChunk]
    """
    text = _clean_text(text)
    words = _tokenise(text)

    if not words:
        return []

    chunks: List[TextChunk] = []
    step = max(chunk_size - overlap, 1)
    total_words = len(words)
    chunk_index = 0
    pos = 0

    while pos < total_words:
        end = min(pos + chunk_size, total_words)
        chunk_words = words[pos:end]

        if len(chunk_words) < MIN_CHUNK_WORDS:
            # Merge tiny tail into the previous chunk instead of creating a stub
            if chunks:
                prev = chunks[-1]
                merged_text = prev.text + " " + " ".join(chunk_words)
                chunks[-1] = TextChunk(
                    chunk_id=prev.chunk_id,
                    module_id=prev.module_id,
                    module_title=prev.module_title,
                    chapter_title=prev.chapter_title,
                    text=merged_text,
                    word_count=len(merged_text.split()),
                    start_page=prev.start_page,
                    end_page=end_page,
                    chunk_index=prev.chunk_index,
                )
            break

        chunk_text = " ".join(chunk_words)
        chunks.append(
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                module_id=module_id,
                module_title=module_title,
                chapter_title=chapter_title,
                text=chunk_text,
                word_count=len(chunk_words),
                start_page=start_page,
                end_page=end_page,
                chunk_index=chunk_index,
            )
        )
        chunk_index += 1
        pos += step

    return chunks


def chunks_to_dict(chunks: List[TextChunk]) -> List[dict]:
    """Serialise a list of TextChunk objects to plain dicts (JSON-safe)."""
    return [
        {
            "chunk_id": c.chunk_id,
            "module_id": c.module_id,
            "module_title": c.module_title,
            "chapter_title": c.chapter_title,
            "text": c.text,
            "word_count": c.word_count,
            "start_page": c.start_page,
            "end_page": c.end_page,
            "chunk_index": c.chunk_index,
            "image_ids": c.image_ids,
        }
        for c in chunks
    ]
