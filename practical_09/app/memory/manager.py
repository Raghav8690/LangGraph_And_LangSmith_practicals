"""Memory manager: insert, deduplicate, conservative updates, deletion, and FAISS sync."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.prompts import CONFLICT_RESOLUTION_PROMPT
from app.database import repository as repo
from app.database.models import FaissIdMap, Memory, MemoryHistory
from app.memory.canonical import (
    canonical_category,
    canonical_key,
    identity_ignores_entity,
    memory_identity,
)
from app.memory.embeddings import EmbeddingService, embedding_service
from app.memory.validator import ConflictResolutionResult, ExtractedMemoryCandidate
from app.memory.vector_store import FaissVectorStore, memory_vector_store
from app.services.llm_service import FallbackLLMService, llm_service

logger = logging.getLogger(__name__)


@dataclass
class MemoryMutationSummary:
    """Summary of memory write actions taken after a turn."""

    inserted: list[Memory]
    updated: list[Memory]
    skipped: int = 0


def _norm_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


class MemoryManager:
    """Coordinates SQLite (source of truth) and FAISS memory.index."""

    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        vector_store: FaissVectorStore | None = None,
        llm: FallbackLLMService | None = None,
    ) -> None:
        self.embedder = embedder or embedding_service
        self.vector_store = vector_store or memory_vector_store
        self.llm = llm or llm_service

    def rebuild_index(self, db: Session) -> int:
        """Rebuild memory.index cleanly from all active memories in SQLite (Section 11)."""
        pairs = repo.rebuild_memory_faiss_mappings(db)
        db.commit()
        if not pairs:
            import numpy as np

            self.vector_store.rebuild([], np.zeros((0, self.embedder.dimension), dtype="float32"))
            return 0
        faiss_ids = [fid for fid, _ in pairs]
        texts = [txt for _, txt in pairs]
        vectors = self.embedder.embed_texts(texts)
        self.vector_store.rebuild(faiss_ids, vectors)
        return len(faiss_ids)

    def ensure_index_consistency(self, db: Session) -> bool:
        """Startup check verifying FAISS vector count matches SQLite active memories."""
        active_count = (
            db.scalar(select(func.count(Memory.id)).where(Memory.status == "active")) or 0
        )
        map_count = db.scalar(select(func.count(FaissIdMap.faiss_id))) or 0
        if active_count != map_count or self.vector_store.total_vectors != active_count:
            logger.info(
                "Rebuilding memory.index for consistency (active=%s, map=%s, faiss=%s)",
                active_count,
                map_count,
                self.vector_store.total_vectors,
            )
            self.rebuild_index(db)
            return True
        return False

    def normalize_existing_memories(self, db: Session) -> dict[str, int]:
        """One-time cleanup: merge active rows that share a canonical identity.

        Keeps the most recently updated row per identity, records old -> new
        values in ``memory_history``, marks the rest ``superseded``, and rebuilds
        ``memory.index``. Safe to run repeatedly.
        """
        rows = db.scalars(
            select(Memory).where(Memory.status == "active").order_by(Memory.updated_at.desc())
        ).all()

        groups: dict[tuple[str, str, str | None], list[Memory]] = {}
        for mem in rows:
            ident = memory_identity(mem.category, mem.entity, mem.memory_key)
            groups.setdefault(ident, []).append(mem)

        groups_merged = 0
        superseded = 0

        for (canon_category, canon_key, _), members in groups.items():
            canonical = members[0]  # newest because rows are ordered by updated_at desc
            canonical.category = canon_category
            canonical.memory_key = canon_key
            if identity_ignores_entity(canonical.category):
                canonical.entity = None

            if len(members) == 1:
                continue

            groups_merged += 1
            for duplicate in members[1:]:
                if _norm_text(duplicate.memory_value) != _norm_text(canonical.memory_value):
                    db.add(
                        MemoryHistory(
                            memory_id=canonical.id,
                            old_value=duplicate.memory_value,
                            new_value=canonical.memory_value,
                            reason="Merged duplicate memory during normalization",
                        )
                    )
                duplicate.status = "superseded"
                superseded += 1

        db.flush()
        self.rebuild_index(db)
        return {"groups_merged": groups_merged, "superseded": superseded}

    async def _resolve_conflict(
        self,
        existing: Memory,
        candidate: ExtractedMemoryCandidate,
        user_message: str,
    ) -> ConflictResolutionResult:
        """Conservatively decide whether a new statement updates an existing memory (Section 7.4)."""
        if candidate.is_tentative:
            return ConflictResolutionResult(
                action="keep_existing",
                reason="Candidate statement is tentative; keeping confirmed memory.",
            )
        prompt = (
            f"USER MESSAGE: {user_message}\n\n"
            f"EXISTING MEMORY:\n"
            f"- category: {existing.category}\n"
            f"- entity: {existing.entity}\n"
            f"- key: {existing.memory_key}\n"
            f"- value: {existing.memory_value}\n"
            f"- text: {existing.memory_text}\n\n"
            f"NEW CANDIDATE:\n"
            f"- value: {candidate.memory_value}\n"
            f"- text: {candidate.memory_text}\n"
            f"- tentative: {candidate.is_tentative}"
        )
        try:
            decision, _, _ = await self.llm.ainvoke_structured(
                [
                    SystemMessage(content=CONFLICT_RESOLUTION_PROMPT),
                    HumanMessage(content=prompt),
                ],
                ConflictResolutionResult,
            )
            return decision
        except Exception as exc:
            logger.warning("Conflict resolution fallback to keep_existing: %s", exc)
            return ConflictResolutionResult(
                action="keep_existing",
                reason="Conflict resolver unavailable; keeping existing memory safely.",
            )

    async def process_candidates(
        self,
        db: Session,
        *,
        user_id: str,
        candidates: list[ExtractedMemoryCandidate],
        source_message_id: str | None,
        user_message: str,
    ) -> MemoryMutationSummary:
        """Validate, deduplicate, insert, or conservatively update extracted memories."""
        inserted: list[Memory] = []
        updated: list[Memory] = []
        skipped = 0
        needs_rebuild = False

        for candidate in candidates:
            # Section 7.4: "I am considering SQLite" is not a confirmed decision.
            if candidate.is_tentative and candidate.category == "decision":
                skipped += 1
                continue

            existing = repo.find_active_memory_by_key(
                db,
                user_id=user_id,
                category=candidate.category,
                entity=candidate.entity,
                memory_key=candidate.memory_key,
            )

            if existing is None:
                mem, faiss_id = repo.create_memory_with_faiss_id(
                    db,
                    user_id=user_id,
                    category=candidate.category,
                    entity=candidate.entity,
                    memory_key=candidate.memory_key,
                    memory_value=candidate.memory_value,
                    memory_text=candidate.memory_text,
                    source_message_id=source_message_id,
                    confidence=candidate.confidence,
                )
                db.commit()
                try:
                    vec = self.embedder.embed_texts([mem.memory_text])
                    self.vector_store.add_vectors([faiss_id], vec)
                except Exception as exc:
                    logger.warning("Vector insert failed, marking rebuild: %s", exc)
                    needs_rebuild = True
                inserted.append(mem)
                continue

            # Exact duplicate check (Section 7.2)
            if _norm_text(existing.memory_value) == _norm_text(candidate.memory_value):
                skipped += 1
                continue

            # Conflicting / changed value check (Section 7.3 & 7.4)
            resolution = await self._resolve_conflict(existing, candidate, user_message)
            if resolution.action == "update":
                repo.update_memory_record(
                    db,
                    existing,
                    memory_value=candidate.memory_value,
                    memory_text=candidate.memory_text,
                    confidence=candidate.confidence,
                    reason=resolution.reason or "Updated from conversation",
                )
                db.commit()
                updated.append(existing)
                needs_rebuild = True
            else:
                skipped += 1

        if needs_rebuild:
            self.rebuild_index(db)

        return MemoryMutationSummary(inserted=inserted, updated=updated, skipped=skipped)

    def patch_memory(
        self,
        db: Session,
        *,
        user_id: str,
        memory_id: str,
        memory_value: str | None = None,
        memory_text: str | None = None,
        category: str | None = None,
        entity: str | None = None,
        memory_key: str | None = None,
        reason: str = "Edited via API",
    ) -> Memory | None:
        """Manually edit a memory in SQLite and resync memory.index."""
        mem = repo.get_memory(db, user_id, memory_id)
        if mem is None:
            return None
        repo.update_memory_record(
            db,
            mem,
            memory_value=memory_value,
            memory_text=memory_text,
            category=category,
            entity=entity,
            memory_key=memory_key,
            reason=reason,
        )
        db.commit()
        self.rebuild_index(db)
        db.refresh(mem)
        return mem

    def delete_memory(self, db: Session, *, user_id: str, memory_id: str) -> bool:
        """Delete a memory from SQLite and rebuild memory.index (Section 11)."""
        deleted = repo.delete_memory_record(db, user_id, memory_id)
        if not deleted:
            return False
        db.commit()
        self.rebuild_index(db)
        return True


memory_manager = MemoryManager()
