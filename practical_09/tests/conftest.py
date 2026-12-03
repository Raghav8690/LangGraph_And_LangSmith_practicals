"""Shared pytest fixtures: isolated SQLite DB, dual FAISS stores, deterministic embedder."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from app.core.config import ProviderSpec, settings
from app.database import connection as db_conn
from app.database import repository as repo
from app.database.models import Base
from app.memory.embeddings import embedding_service
from app.memory.manager import memory_manager
from app.memory.retriever import memory_retriever
from app.memory.vector_store import FaissVectorStore, memory_vector_store
from app.rag.pipeline import rag_pipeline
from app.rag.retriever import rag_retriever
from app.rag.vector_store import rag_vector_store


class DeterministicTestEmbedder:
    """Fast bag-of-words hashed 384-dim embedder for deterministic offline tests."""

    dimension: int = 384

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype="float32")
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", str(text).lower())
            if not tokens:
                matrix[row_idx, 0] = 1.0
                continue
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                matrix[row_idx, bucket] += sign
        faiss.normalize_L2(matrix)
        return matrix


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch):
    """Isolate SQLite DB, uploads dir, and both FAISS indexes per test."""
    db_path = tmp_path / "test_memory.db"
    mem_idx_path = tmp_path / "test_memory.index"
    rag_idx_path = tmp_path / "test_rag.index"
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    test_engine = db_conn.create_sqlite_engine(db_path)
    TestSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=test_engine)

    monkeypatch.setattr(db_conn, "engine", test_engine)
    monkeypatch.setattr(db_conn, "SessionLocal", TestSessionLocal)
    monkeypatch.setattr(repo, "engine", test_engine)

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "uploads_dir", uploads_dir)
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "memory_index_path", mem_idx_path)
    monkeypatch.setattr(settings, "rag_index_path", rag_idx_path)

    test_embedder = DeterministicTestEmbedder()
    embedding_service.set_embedder(test_embedder)

    mem_store = FaissVectorStore(index_path=mem_idx_path, dimension=384)
    rag_store = FaissVectorStore(index_path=rag_idx_path, dimension=384)

    monkeypatch.setattr(memory_manager, "vector_store", mem_store)
    monkeypatch.setattr(memory_retriever, "vector_store", mem_store)
    monkeypatch.setattr(rag_pipeline, "vector_store", rag_store)
    monkeypatch.setattr(rag_pipeline, "uploads_dir", uploads_dir)
    monkeypatch.setattr(rag_retriever, "vector_store", rag_store)

    # Also patch module-level references imported in app.main / graphs
    import app.memory.vector_store as mem_vs_mod
    import app.rag.vector_store as rag_vs_mod

    monkeypatch.setattr(mem_vs_mod, "memory_vector_store", mem_store)
    monkeypatch.setattr(rag_vs_mod, "rag_vector_store", rag_store)

    with db_conn.session_scope() as db:
        repo.ensure_default_user(db, settings.default_user_id)

    yield {
        "tmp_path": tmp_path,
        "SessionLocal": TestSessionLocal,
        "mem_store": mem_store,
        "rag_store": rag_store,
    }

    test_engine.dispose()


def make_provider_spec(name: str, model: str) -> ProviderSpec:
    return ProviderSpec(provider=name, model=model, api_key="test-key", temperature=0.0)
