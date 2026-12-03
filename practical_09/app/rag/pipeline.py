"""Document ingestion pipeline: parse -> chunk -> SQLite -> embed -> FAISS rag.index."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from uuid import uuid4

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database import repository as repo
from app.database.models import Document, DocumentChunk, RagFaissIdMap
from app.memory.embeddings import EmbeddingService, embedding_service
from app.memory.vector_store import FaissVectorStore
from app.rag.chunker import chunk_segments
from app.rag.parser import parse_document
from app.rag.vector_store import rag_vector_store

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


def _safe_filename(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base) or "document"


class RagIngestionPipeline:
    """Coordinates document parsing, chunking, SQLite storage, and FAISS rag.index."""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        vector_store: FaissVectorStore | None = None,
        uploads_dir: Path | None = None,
    ) -> None:
        self.embedder = embedder or embedding_service
        self.vector_store = vector_store or rag_vector_store
        self.uploads_dir = uploads_dir or settings.uploads_dir

    def rebuild_index(self, db: Session) -> int:
        """Rebuild rag.index from all document chunks stored in SQLite."""
        pairs = repo.rebuild_rag_faiss_mappings(db)
        db.commit()
        if not pairs:
            self.vector_store.rebuild([], np.zeros((0, self.embedder.dimension), dtype="float32"))
            return 0
        faiss_ids = [fid for fid, _ in pairs]
        texts = [txt for _, txt in pairs]
        vectors = self.embedder.embed_texts(texts)
        self.vector_store.rebuild(faiss_ids, vectors)
        return len(faiss_ids)

    def ensure_index_consistency(self, db: Session) -> bool:
        """Verify rag.index matches SQLite document_chunks count on startup."""
        chunk_count = db.scalar(select(func.count(DocumentChunk.id))) or 0
        map_count = db.scalar(select(func.count(RagFaissIdMap.faiss_id))) or 0
        if chunk_count != map_count or self.vector_store.total_vectors != chunk_count:
            logger.info(
                "Rebuilding rag.index for consistency (chunks=%s, map=%s, faiss=%s)",
                chunk_count,
                map_count,
                self.vector_store.total_vectors,
            )
            self.rebuild_index(db)
            return True
        return False

    def ingest_bytes(
        self,
        db: Session,
        *,
        user_id: str,
        filename: str,
        content_bytes: bytes,
    ) -> Document:
        """Store uploaded PDF/DOCX file, extract & chunk text, save to SQLite, and index in FAISS."""
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError("Only .pdf and .docx files are supported.")
        if not content_bytes:
            raise ValueError("Uploaded file is empty.")

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _safe_filename(filename)
        stored_path = self.uploads_dir / f"{uuid4().hex[:12]}_{safe_name}"
        stored_path.write_bytes(content_bytes)

        try:
            segments = parse_document(stored_path, ext.lstrip("."))
            chunks = chunk_segments(segments)
            if not chunks:
                raise ValueError(f"No readable text could be extracted from '{filename}'.")

            doc, faiss_pairs = repo.create_document_with_chunks(
                db,
                user_id=user_id,
                filename=safe_name,
                file_type=ext.lstrip("."),
                file_path=str(stored_path),
                chunks=chunks,
            )
            db.commit()

            faiss_ids = [fid for fid, _ in faiss_pairs]
            texts = [txt for _, txt in faiss_pairs]
            vectors = self.embedder.embed_texts(texts)
            self.vector_store.add_vectors(faiss_ids, vectors)
            db.refresh(doc)
            return doc
        except Exception:
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise

    def delete_document(self, db: Session, *, user_id: str, document_id: str) -> bool:
        """Delete document from SQLite, disk, and rebuild rag.index."""
        doc = repo.delete_document(db, user_id, document_id)
        if doc is None:
            return False
        file_path = Path(doc.file_path)
        db.commit()
        if file_path.is_file():
            file_path.unlink(missing_ok=True)
        self.rebuild_index(db)
        return True


rag_pipeline = RagIngestionPipeline()
