"""Tests for canonical memory identity, update-on-change, and duplicate merging."""

from __future__ import annotations

import asyncio
from datetime import timedelta

from app.core.config import settings
from app.database import repository as repo
from app.database.connection import session_scope
from app.database.models import utc_now
from app.memory.canonical import (
    canonical_entity,
    canonical_key,
    memory_identity,
)
from app.memory.manager import MemoryManager
from app.memory.validator import ConflictResolutionResult, ExtractedMemoryCandidate
from app.services.llm_service import FallbackLLMService, ProviderClient
from tests.conftest import make_provider_spec


class _FakeUpdateResolverClient:
    def with_structured_output(self, _schema):
        class _Runner:
            async def ainvoke(self, _messages):
                return ConflictResolutionResult(action="update", reason="User changed the value")

        return _Runner()


def test_canonical_identity_collapses_aliases_and_user_entities():
    assert canonical_key("", "user_name") == "name"
    assert canonical_key("", "full_name") == "name"
    assert canonical_key("", "user_role") == "role"
    assert canonical_entity("profile", "user") is None
    assert canonical_entity("profile", "Aryan") is None
    assert canonical_entity("project", "LocalLens") == "locallens"
    assert memory_identity("profile", "aryan", "user_name") == ("profile", "name", None)
    assert memory_identity("project", "LocalLens", "backend") == ("project", "backend", "locallens")


def test_name_variant_updates_same_memory_and_records_history(isolated_env):
    fake_llm = FallbackLLMService(specs=[], timeout_seconds=5.0)
    fake_llm.set_candidates(
        [ProviderClient(make_provider_spec("openai", "gpt-4o-mini"), _FakeUpdateResolverClient())]
    )
    manager = MemoryManager(vector_store=isolated_env["mem_store"], llm=fake_llm)

    with session_scope() as db:
        # Legacy row written with a non-canonical key/entity (simulates old extraction).
        original, _ = repo.create_memory_with_faiss_id(
            db,
            user_id=settings.default_user_id,
            category="profile",
            entity="user",
            memory_key="user_name",
            memory_value="Rahul",
            memory_text="The user's name is Rahul.",
            source_message_id=None,
            confidence=0.99,
        )
        db.commit()
        original_id = original.id

        # New statement in a different chat, using the canonical key and no entity.
        candidate = ExtractedMemoryCandidate(
            category="profile",
            entity=None,
            memory_key="name",
            memory_value="Gemini",
            memory_text="The user's name is Gemini.",
            confidence=0.99,
        )
        summary = asyncio.run(
            manager.process_candidates(
                db,
                user_id=settings.default_user_id,
                candidates=[candidate],
                source_message_id=None,
                user_message="My name is Gemini.",
            )
        )

        assert len(summary.inserted) == 0
        assert len(summary.updated) == 1

        active = repo.list_memories(db, settings.default_user_id, status="active")
        names = [m for m in active if canonical_key(m.category, m.memory_key) == "name"]
        assert len(names) == 1
        assert names[0].id == original_id
        assert names[0].memory_value == "Gemini"
        assert any(h.old_value == "Rahul" and h.new_value == "Gemini" for h in names[0].history)
        assert isolated_env["mem_store"].total_vectors == 1


def test_normalize_existing_memories_merges_duplicates(isolated_env):
    manager = MemoryManager(vector_store=isolated_env["mem_store"])
    older = utc_now() - timedelta(minutes=10)
    newer = utc_now()

    with session_scope() as db:
        first, _ = repo.create_memory_with_faiss_id(
            db,
            user_id=settings.default_user_id,
            category="profile",
            entity=None,
            memory_key="name",
            memory_value="Aryan",
            memory_text="The user's name is Aryan.",
            source_message_id=None,
            confidence=0.99,
        )
        first.updated_at = older

        second, _ = repo.create_memory_with_faiss_id(
            db,
            user_id=settings.default_user_id,
            category="profile",
            entity="user",
            memory_key="user_name",
            memory_value="Gemini",
            memory_text="The user's name is Gemini.",
            source_message_id=None,
            confidence=0.99,
        )
        second.updated_at = newer

        third, _ = repo.create_memory_with_faiss_id(
            db,
            user_id=settings.default_user_id,
            category="profile",
            entity="aryan",
            memory_key="name",
            memory_value="Aryan",
            memory_text="The user's name is Aryan.",
            source_message_id=None,
            confidence=0.9,
        )
        third.updated_at = older
        db.commit()

        summary = manager.normalize_existing_memories(db)

        assert summary["groups_merged"] == 1
        assert summary["superseded"] == 2

        active = repo.list_memories(db, settings.default_user_id, status="active")
        names = [m for m in active if canonical_key(m.category, m.memory_key) == "name"]
        assert len(names) == 1
        assert names[0].memory_value == "Gemini"
        assert names[0].entity is None

        superseded = repo.list_memories(db, settings.default_user_id, status="superseded")
        assert len(superseded) == 2
        assert any(h.old_value == "Aryan" and h.new_value == "Gemini" for h in names[0].history)
        assert isolated_env["mem_store"].total_vectors == 1
