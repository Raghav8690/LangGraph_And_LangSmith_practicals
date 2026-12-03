"""Semantic document chunk retrieval from FAISS rag.index + SQLite."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import settings
from app.database import repository as repo
from app.memory.embeddings import EmbeddingService, embedding_service
from app.memory.vector_store import FaissVectorStore
from app.rag.vector_store import rag_vector_store


class RagRetriever:
    """Embeds query, searches rag.index FAISS, and returns ranked document chunks."""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        vector_store: FaissVectorStore | None = None,
    ) -> None:
        self.embedder = embedder or embedding_service
        self.vector_store = vector_store or rag_vector_store

    def retrieve(
        self,
        db: Session,
        *,
        user_id: str,
        query: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        max_chars: int = 4500,
        min_score: float | None = None,
    ) -> list[dict]:
        """Search rag.index and return matching chunk dicts with similarity scores.

        Chunks scoring below ``RAG_MIN_SCORE`` are treated as "no relevant
        document information" so callers can answer from general knowledge with
        a disclaimer instead of grounding on weak matches.
        """
        if not query.strip() or self.vector_store.total_vectors == 0:
            return []

        k = top_k or settings.rag_top_k
        threshold = settings.rag_min_score if min_score is None else min_score
        query_vec = self.embedder.embed_query(query)
        fetch_k = max(k * 3, 10) if document_ids else max(k * 2, k)
        hits = [
            (fid, score)
            for fid, score in self.vector_store.search(query_vec, top_k=fetch_k)
            if score >= threshold
        ]
        if not hits:
            return []

        score_by_fid = {fid: score for fid, score in hits}
        chunks = repo.get_chunks_by_faiss_ids(
            db,
            user_id=user_id,
            faiss_ids=[fid for fid, _ in hits],
            document_ids=document_ids,
        )

        # Map chunk_id -> faiss_id via query order: repo preserves FAISS rank order
        # Let's match scores in rank order by looking up corresponding faiss hits.
        selected: list[dict] = []
        used_chars = 0
        # Build quick lookup from chunk_id -> score using RagFaissIdMap is unnecessary if we fetch score via db or attach score
        from sqlalchemy import select
        from app.database.models import RagFaissIdMap

        cids = [c["chunk_id"] for c in chunks]
        if cids:
            maps = db.scalars(select(RagFaissIdMap).where(RagFaissIdMap.chunk_id.in_(cids))).all()
            cid_to_score = {m.chunk_id: score_by_fid.get(m.faiss_id, 0.0) for m in maps}
        else:
            cid_to_score = {}

        for chunk in chunks:
            score = cid_to_score.get(chunk["chunk_id"], 0.0)
            if used_chars + len(chunk["content"]) > max_chars and selected:
                break
            used_chars += len(chunk["content"])
            selected.append({**chunk, "score": round(score, 4)})
            if len(selected) >= k:
                break

        return selected


rag_retriever = RagRetriever()
