"""
vector_store.py
---------------
Thin wrapper around a FAISS flat index with an accompanying JSON metadata
store. Designed to be:

  * built once by the ingestion pipeline
  * loaded read-only at API startup
  * queried at sub-millisecond latency without touching the original PDF

Two files are written to disk:
  vector.index        – FAISS binary index (IndexFlatIP for inner product /
                         cosine similarity on L2-normalised vectors)
  vector_metadata.json – list of metadata dicts, one per vector, in the same
                          order as the FAISS index rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np


class VectorStore:
    """
    Wraps a FAISS IndexFlatIP index with JSON-backed metadata.

    All vectors must be L2-normalised before insertion so that inner-product
    search is equivalent to cosine similarity.
    """

    def __init__(self, dim: int) -> None:
        """
        Parameters
        ----------
        dim : Embedding dimensionality. Must match the vectors added via
              :meth:`add`.
        """
        self.dim = dim
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(dim)
        self._metadata: List[Dict[str, Any]] = []

    # ── Build-time API ────────────────────────────────────────────────────────

    def add(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """
        Add a batch of vectors and their corresponding metadata entries.

        Parameters
        ----------
        vectors  : float32 array of shape (N, dim). Should be L2-normalised.
        metadata : List of N dicts, one per vector.
        """
        if len(vectors) != len(metadata):
            raise ValueError(
                f"vectors ({len(vectors)}) and metadata ({len(metadata)}) "
                "must have the same length."
            )
        vectors = np.asarray(vectors, dtype="float32")
        self._index.add(vectors)
        self._metadata.extend(metadata)

    def save(self, index_path: str, metadata_path: str) -> None:
        """
        Persist the FAISS index and metadata to disk.

        Parameters
        ----------
        index_path    : Path for the FAISS binary file (e.g. ``index/vector.index``).
        metadata_path : Path for the JSON metadata file.
        """
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, index_path)
        with open(metadata_path, "w", encoding="utf-8") as fh:
            json.dump(self._metadata, fh, ensure_ascii=False, indent=2)

    # ── Query-time API ────────────────────────────────────────────────────────

    @classmethod
    def load(cls, index_path: str, metadata_path: str) -> "VectorStore":
        """
        Load a previously saved store from disk.

        Returns
        -------
        VectorStore instance ready for :meth:`search`.
        """
        index: faiss.IndexFlatIP = faiss.read_index(index_path)
        with open(metadata_path, "r", encoding="utf-8") as fh:
            metadata: List[Dict[str, Any]] = json.load(fh)

        store = cls.__new__(cls)
        store.dim = index.d
        store._index = index
        store._metadata = metadata
        return store

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        filter_type: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Retrieve the *top_k* most similar entries.

        Parameters
        ----------
        query_vector : float32 array of shape (1, dim) or (dim,).
        top_k        : Maximum number of results to return.
        filter_type  : If set to ``"chunk"`` or ``"image"``, restricts results
                       to that entry type. Filters are applied post-retrieval
                       by over-fetching from FAISS.

        Returns
        -------
        List of (metadata_dict, score) tuples, descending by score.
        """
        query_vector = np.asarray(query_vector, dtype="float32")
        if query_vector.ndim == 1:
            query_vector = query_vector[None, :]  # (1, dim)

        # Over-fetch when filtering to compensate for discarded entries
        fetch_k = top_k * 5 if filter_type else top_k
        fetch_k = min(fetch_k, self._index.ntotal)

        if fetch_k == 0:
            return []

        scores_arr, indices_arr = self._index.search(query_vector, fetch_k)
        scores: List[float] = scores_arr[0].tolist()
        indices: List[int] = indices_arr[0].tolist()

        results: List[Tuple[Dict[str, Any], float]] = []
        for idx, score in zip(indices, scores):
            if idx < 0:          # FAISS returns -1 for empty slots
                continue
            meta = self._metadata[idx]
            if filter_type and meta.get("type") != filter_type:
                continue
            results.append((meta, float(score)))
            if len(results) >= top_k:
                break

        return results

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal
