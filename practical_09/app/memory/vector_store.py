"""Reusable FAISS IndexIDMap2(IndexFlatIP) wrapper with disk persistence and backups."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from app.core.config import settings


class FaissVectorStore:
    """Manages an exact-cosine (normalized inner product) FAISS index mapped by int64 IDs."""

    def __init__(self, index_path: Path, dimension: int = 384) -> None:
        self.index_path = Path(index_path)
        self.dimension = dimension
        self._lock = threading.RLock()
        self._index = self._load_or_create()

    def _new_empty_index(self) -> faiss.IndexIDMap2:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dimension))

    def _load_or_create(self) -> faiss.IndexIDMap2:
        if self.index_path.is_file():
            try:
                loaded = faiss.read_index(str(self.index_path))
                if loaded.d == self.dimension:
                    return loaded
            except Exception:
                pass
        return self._new_empty_index()

    @property
    def total_vectors(self) -> int:
        with self._lock:
            return int(self._index.ntotal)

    def save(self) -> None:
        """Persist index to disk, keeping a backup of the previous index file."""
        with self._lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            if self.index_path.is_file():
                backup_path = self.index_path.with_suffix(self.index_path.suffix + ".bak")
                shutil.copy2(self.index_path, backup_path)
            faiss.write_index(self._index, str(self.index_path))

    def reload(self) -> None:
        """Reload index from disk."""
        with self._lock:
            self._index = self._load_or_create()

    def add_vectors(self, faiss_ids: Sequence[int], vectors: np.ndarray) -> None:
        """Add normalized float32 vectors with explicit integer IDs and persist."""
        if len(faiss_ids) == 0:
            return
        with self._lock:
            arr = np.asarray(vectors, dtype="float32")
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            faiss.normalize_L2(arr)
            ids_arr = np.asarray(list(faiss_ids), dtype="int64")
            self._index.add_with_ids(arr, ids_arr)
            self.save()

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[tuple[int, float]]:
        """Return [(faiss_id, score), ...] ignoring FAISS -1 empty slots."""
        with self._lock:
            if self._index.ntotal == 0 or top_k <= 0:
                return []
            q = np.asarray(query_vector, dtype="float32")
            if q.ndim == 1:
                q = q.reshape(1, -1)
            faiss.normalize_L2(q)
            k = min(top_k, int(self._index.ntotal))
            scores, ids = self._index.search(q, k)
            results: list[tuple[int, float]] = []
            for fid, score in zip(ids[0], scores[0]):
                if int(fid) == -1:
                    continue
                results.append((int(fid), float(score)))
            return results

    def rebuild(self, faiss_ids: Sequence[int], vectors: np.ndarray) -> None:
        """Rebuild the entire FAISS index from scratch and save (Section 11)."""
        with self._lock:
            fresh = self._new_empty_index()
            if len(faiss_ids) > 0:
                arr = np.asarray(vectors, dtype="float32")
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                faiss.normalize_L2(arr)
                ids_arr = np.asarray(list(faiss_ids), dtype="int64")
                fresh.add_with_ids(arr, ids_arr)
            self._index = fresh
            self.save()


memory_vector_store = FaissVectorStore(
    index_path=settings.memory_index_path,
    dimension=settings.embedding_dimension,
)
