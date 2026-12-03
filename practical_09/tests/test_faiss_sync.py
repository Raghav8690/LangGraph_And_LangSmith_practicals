"""Tests for dual FAISS index separation and SQLite <-> FAISS rebuild consistency."""

from __future__ import annotations

import asyncio

from app.core.config import settings
from app.database import repository as repo
from app.database.connection import session_scope
from app.memory.manager import MemoryManager
from app.memory.validator import ExtractedMemoryCandidate
from app.rag.pipeline import RagIngestionPipeline


def test_dual_faiss_indexes_are_isolated_and_rebuild_on_desync(isolated_env):
    mem_store = isolated_env["mem_store"]
    rag_store = isolated_env["rag_store"]
    manager = MemoryManager(vector_store=mem_store)
    pipeline = RagIngestionPipeline(vector_store=rag_store, uploads_dir=isolated_env["tmp_path"] / "uploads")

    with session_scope() as db:
        asyncio.run(
            manager.process_candidates(
                db,
                user_id=settings.default_user_id,
                candidates=[
                    ExtractedMemoryCandidate(
                        category="goal",
                        entity=None,
                        memory_key="career_goal",
                        memory_value="Build AI engineering portfolio",
                        memory_text="User wants to build an AI engineering portfolio.",
                        confidence=0.92,
                    )
                ],
                source_message_id=None,
                user_message="I want to build an AI engineering portfolio.",
            )
        )

        # Memory index has 1 vector; RAG index must still have 0
        assert mem_store.total_vectors == 1
        assert rag_store.total_vectors == 0

        # Simulate FAISS desync (empty index on disk while SQLite still holds the memory)
        import numpy as np

        mem_store.rebuild([], np.zeros((0, 384), dtype="float32"))
        assert mem_store.total_vectors == 0

        rebuilt = manager.ensure_index_consistency(db)
        assert rebuilt is True
        assert mem_store.total_vectors == 1

        # Verify RAG index remains untouched
        assert rag_store.total_vectors == 0
        assert pipeline.ensure_index_consistency(db) is False
