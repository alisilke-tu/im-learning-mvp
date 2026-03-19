"""
embedder.py
-----------
Provides a unified Embedder class that wraps:

  * SentenceTransformer (all-MiniLM-L6-v2) for text embeddings
  * CLIP (openai/clip-vit-base-patch32) for image embeddings

Both produce 384-dimensional (text) and 512-dimensional (CLIP) vectors.
For cross-modal retrieval the system uses the *text* encoder for both text
and image-description embeddings so they share a common vector space.
CLIP image embeddings are stored as a secondary representation for potential
future visual-similarity search.
"""

from __future__ import annotations

from typing import List, Union

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer


# ── Model identifiers ─────────────────────────────────────────────────────────

TEXT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"


class Embedder:
    """
    Lazy-loading wrapper around a SentenceTransformer text encoder.

    The CLIP model is loaded on demand via :meth:`embed_image` so that the
    heavier vision dependencies are only incurred when image embedding is
    explicitly requested.
    """

    def __init__(self, device: str = "cpu") -> None:
        self._device = device
        self._text_model: SentenceTransformer | None = None
        self._clip_model = None
        self._clip_processor = None

    # ── Text embedding ────────────────────────────────────────────────────────

    @property
    def text_model(self) -> SentenceTransformer:
        if self._text_model is None:
            self._text_model = SentenceTransformer(TEXT_MODEL_ID, device=self._device)
        return self._text_model

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 64,
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encodes a list of strings into a (N, dim) float32 numpy array.

        Parameters
        ----------
        texts         : Input sentences / passages.
        batch_size    : Inference batch size.
        normalize     : L2-normalize output vectors (recommended for cosine sim.).
        show_progress : Display a tqdm progress bar.

        Returns
        -------
        np.ndarray of shape (N, dim), dtype float32.
        """
        if not texts:
            return np.empty((0, self.text_dim), dtype="float32")

        vectors = self.text_model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vectors.astype("float32")

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Convenience wrapper for single-query inference. Returns shape (1, dim)."""
        return self.embed_texts([query], normalize=normalize)

    @property
    def text_dim(self) -> int:
        """Dimensionality of text embedding vectors."""
        return self.text_model.get_sentence_embedding_dimension()

    # ── CLIP image embedding ──────────────────────────────────────────────────

    def _load_clip(self) -> None:
        """Lazily loads the CLIP model and processor."""
        if self._clip_model is None:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            self._clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
            self._clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(self._device)
            self._clip_model.eval()
            self._torch = torch

    def embed_image(self, pil_image: Image.Image, normalize: bool = True) -> np.ndarray:
        """
        Generates a CLIP visual embedding for a single PIL image.

        Returns
        -------
        np.ndarray of shape (1, 512), dtype float32.
        """
        self._load_clip()
        inputs = self._clip_processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with self._torch.no_grad():
            features = self._clip_model.get_image_features(**inputs)
        vec = features.cpu().numpy().astype("float32")
        if normalize:
            norms = np.linalg.norm(vec, axis=1, keepdims=True)
            vec = vec / np.clip(norms, a_min=1e-12, a_max=None)
        return vec

    def embed_images(
        self, pil_images: List[Image.Image], normalize: bool = True
    ) -> np.ndarray:
        """
        Encodes a list of PIL images. Returns shape (N, 512).
        """
        if not pil_images:
            return np.empty((0, 512), dtype="float32")
        vectors = np.vstack([self.embed_image(img, normalize) for img in pil_images])
        return vectors
