"""Tests for cross-session memory retrieval and user isolation (Section 9 & 15)."""

from __future__ import annotations

import asyncio

from app.core.config import settings
from app.database import repository as repo
from app.database.connection import session_scope
from app.memory.manager import MemoryManager
from app.memory.retriever import MemoryRetriever
from app.memory.validator import ExtractedMemoryCandidate


def test_cross_session_retrieval_and_user_isolation(isolated_env):
    manager = MemoryManager(vector_store=isolated_env["mem_store"])
    retriever = MemoryRetriever(vector_store=isolated_env["mem_store"])

    with session_scope() as db:
        repo.ensure_default_user(db, "other-user")

        c1 = ExtractedMemoryCandidate(
            category="technical",
            entity="LocalLens",
            memory_key="backend",
            memory_value="FastAPI",
            memory_text="LocalLens backend uses FastAPI and Python.",
            confidence=0.99,
        )
        c_other = ExtractedMemoryCandidate(
            category="technical",
            entity="OtherApp",
            memory_key="backend",
            memory_value="Django",
            memory_text="OtherApp backend uses Django.",
            confidence=0.99,
        )

        asyncio.run(
            manager.process_candidates(
                db,
                user_id=settings.default_user_id,
                candidates=[c1],
                source_message_id=None,
                user_message="LocalLens uses FastAPI",
            )
        )
        asyncio.run(
            manager.process_candidates(
                db,
                user_id="other-user",
                candidates=[c_other],
                source_message_id=None,
                user_message="OtherApp uses Django",
            )
        )

        # Query in a brand-new session for default-user; should only see default-user's memory
        hits = retriever.retrieve(
            db,
            user_id=settings.default_user_id,
            query="How does my backend work with Python?",
            top_k=5,
        )
        assert len(hits) == 1
        assert hits[0].memory.user_id == settings.default_user_id
        assert hits[0].memory.memory_value == "FastAPI"
