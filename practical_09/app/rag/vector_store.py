"""Dedicated FAISS vector store for uploaded document chunks (data/rag.index)."""

from __future__ import annotations

from app.core.config import settings
from app.memory.vector_store import FaissVectorStore

rag_vector_store = FaissVectorStore(
    index_path=settings.rag_index_path,
    dimension=settings.embedding_dimension,
)
