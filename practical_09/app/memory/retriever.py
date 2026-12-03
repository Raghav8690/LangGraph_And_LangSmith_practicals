"""Semantic memory retrieval from FAISS memory.index + SQLite (Section 9)."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.config import settings
from app.database import repository as repo
from app.database.models import Memory
from app.memory.embeddings import EmbeddingService, embedding_service
from app.memory.vector_store import FaissVectorStore, memory_vector_store


@dataclass
class RetrievedMemory:
    """Memory record paired with its FAISS cosine similarity score."""

    memory: Memory
    score: float

    def to_dict(self) -> dict:
        return {
            "id": self.memory.id,
            "category": self.memory.category,
            "entity": self.memory.entity,
            "memory_key": self.memory.memory_key,
            "memory_value": self.memory.memory_value,
            "memory_text": self.memory.memory_text,
            "confidence": self.memory.confidence,
            "score": round(self.score, 4),
        }


class MemoryRetriever:
    """Embeds query, searches FAISS memory.index, and fetches SQLite records."""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        vector_store: FaissVectorStore | None = None,
    ) -> None:
        self.embedder = embedder or embedding_service
        self.vector_store = vector_store or memory_vector_store

    def retrieve(
        self,
        db: Session,
        *,
        user_id: str,
        query: str,
        top_k: int | None = None,
        max_chars: int = 2000,
    ) -> list[RetrievedMemory]:
        """Retrieve relevant active memories for user_id without leaking other users."""
        if not query.strip() or self.vector_store.total_vectors == 0:
            return []

        k = top_k or settings.memory_top_k
        query_vec = self.embedder.embed_query(query)
        # Over-fetch slightly in case inactive/other-user records occupy top slots
        hits = self.vector_store.search(query_vec, top_k=max(k * 2, k))
        if not hits:
            return []

        score_by_fid = {fid: score for fid, score in hits}
        memories = repo.get_memories_by_faiss_ids(
            db,
            user_id=user_id,
            faiss_ids=[fid for fid, _ in hits],
            active_only=True,
        )

        selected: list[RetrievedMemory] = []
        seen_ids: set[str] = set()
        used_chars = 0

        for mem in memories:
            if mem.id in seen_ids:
                continue
            seen_ids.add(mem.id)
            fid = mem.faiss_mapping.faiss_id if mem.faiss_mapping else -1
            score = score_by_fid.get(fid, 0.0)
            if used_chars + len(mem.memory_text) > max_chars and selected:
                break
            used_chars += len(mem.memory_text)
            selected.append(RetrievedMemory(memory=mem, score=score))
            if len(selected) >= k:
                break

        return selected


memory_retriever = MemoryRetriever()
