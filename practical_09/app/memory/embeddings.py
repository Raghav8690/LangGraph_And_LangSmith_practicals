"""Shared SentenceTransformers embedding service (all-MiniLM-L6-v2, 384-dim)."""

from __future__ import annotations

import threading
from typing import Protocol, Sequence

import faiss
import numpy as np

from app.core.config import settings


class EmbedderProtocol(Protocol):
    """Protocol allowing deterministic test embedders alongside SentenceTransformer."""

    dimension: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings of shape (N, dimension)."""
        ...


class SentenceTransformerEmbedder:
    """Thread-safe lazy loader for a single consistent SentenceTransformer model."""

    def __init__(self, model_name: str | None = None, dimension: int = 384) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self.dimension = dimension
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized float32 matrix of shape (len(texts), dimension)."""
        text_list = [str(t) for t in texts]
        if not text_list:
            return np.zeros((0, self.dimension), dtype="float32")
        model = self._get_model()
        vectors = model.encode(text_list, convert_to_numpy=True)
        arr = np.asarray(vectors, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        faiss.normalize_L2(arr)
        return arr


class EmbeddingService:
    """Application-wide embedding facade ensuring one model for writes and queries."""

    def __init__(self, embedder: EmbedderProtocol | None = None) -> None:
        self._embedder: EmbedderProtocol = embedder or SentenceTransformerEmbedder(
            model_name=settings.embedding_model_name,
            dimension=settings.embedding_dimension,
        )

    @property
    def dimension(self) -> int:
        return self._embedder.dimension

    def set_embedder(self, embedder: EmbedderProtocol) -> None:
        """Swap underlying embedder (primarily for unit tests)."""
        self._embedder = embedder

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Generate normalized float32 vectors for a batch of texts."""
        arr = np.asarray(self._embedder.encode(texts), dtype="float32")
        if arr.size == 0:
            return np.zeros((0, self.dimension), dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        faiss.normalize_L2(arr)
        return arr

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized float32 query vector of shape (1, dimension)."""
        return self.embed_texts([query])


embedding_service = EmbeddingService()
