"""Tests for MemoryManager: insert, deduplicate, conservative updates, history, delete."""

from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage

from app.core.config import settings
from app.database import repository as repo
from app.database.connection import session_scope
from app.memory.manager import MemoryManager
from app.memory.validator import ConflictResolutionResult, ExtractedMemoryCandidate
from app.services.llm_service import FallbackLLMService, ProviderClient
from tests.conftest import make_provider_spec


class _FakeUpdateResolverClient:
    def with_structured_output(self, _schema):
        class _Runner:
            async def ainvoke(self, _messages):
                return ConflictResolutionResult(action="update", reason="Explicit migration")

        return _Runner()


def test_insert_deduplicate_update_and_delete(isolated_env):
    fake_llm = FallbackLLMService(specs=[], timeout_seconds=5.0)
    fake_llm.set_candidates(
        [ProviderClient(make_provider_spec("openai", "gpt-4o-mini"), _FakeUpdateResolverClient())]
    )
    manager = MemoryManager(vector_store=isolated_env["mem_store"], llm=fake_llm)

    with session_scope() as db:
        conv = repo.get_or_create_conversation(db, settings.default_user_id, first_question="LocalLens stack")
        msg = repo.add_message(db, conv, "user", "LocalLens uses Supabase for its database.")

        # 1. Insert new confirmed decision
        c1 = ExtractedMemoryCandidate(
            category="decision",
            entity="LocalLens",
            memory_key="database",
            memory_value="Supabase",
            memory_text="LocalLens uses Supabase for its database.",
            confidence=0.95,
        )
        res1 = asyncio.run(
            manager.process_candidates(
                db,
                user_id=settings.default_user_id,
                candidates=[c1],
                source_message_id=msg.id,
                user_message=msg.content,
            )
        )
        assert len(res1.inserted) == 1
        assert isolated_env["mem_store"].total_vectors == 1

        # 2. Exact duplicate is skipped
        res2 = asyncio.run(
            manager.process_candidates(
                db,
                user_id=settings.default_user_id,
                candidates=[c1],
                source_message_id=msg.id,
                user_message=msg.content,
            )
        )
        assert len(res2.inserted) == 0
        assert res2.skipped == 1

        # 3. Tentative statement ("considering SQLite") does NOT overwrite confirmed Supabase
        tentative = ExtractedMemoryCandidate(
            category="decision",
            entity="LocalLens",
            memory_key="database",
            memory_value="SQLite",
            memory_text="User is considering SQLite for LocalLens.",
            confidence=0.85,
            is_tentative=True,
        )
        res3 = asyncio.run(
            manager.process_candidates(
                db,
                user_id=settings.default_user_id,
                candidates=[tentative],
                source_message_id=msg.id,
                user_message="I am considering SQLite.",
            )
        )
        assert len(res3.updated) == 0
        assert res3.skipped == 1

        # 4. Explicit confirmed migration updates memory + writes MemoryHistory + rebuilds FAISS
        confirmed_update = ExtractedMemoryCandidate(
            category="decision",
            entity="LocalLens",
            memory_key="database",
            memory_value="SQLite",
            memory_text="LocalLens migrated from Supabase to SQLite for its database.",
            confidence=0.98,
            is_tentative=False,
        )
        res4 = asyncio.run(
            manager.process_candidates(
                db,
                user_id=settings.default_user_id,
                candidates=[confirmed_update],
                source_message_id=msg.id,
                user_message="I used Supabase earlier, but I have moved to SQLite.",
            )
        )
        assert len(res4.updated) == 1
        mem = repo.get_memory(db, settings.default_user_id, res1.inserted[0].id)
        assert mem is not None
        assert mem.memory_value == "SQLite"
        assert len(mem.history) == 1
        assert mem.history[0].old_value == "Supabase"
        assert mem.history[0].new_value == "SQLite"
        assert isolated_env["mem_store"].total_vectors == 1

        # 5. Delete removes from SQLite and rebuilds FAISS index to 0 vectors
        deleted = manager.delete_memory(db, user_id=settings.default_user_id, memory_id=mem.id)
        assert deleted is True
        assert repo.get_memory(db, settings.default_user_id, mem.id) is None
        assert isolated_env["mem_store"].total_vectors == 0
