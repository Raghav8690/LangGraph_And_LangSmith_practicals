"""Memory inspection, editing, semantic search, and FAISS rebuild endpoints (Section 13)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.schemas import (
    MemoryDetailItem,
    MemoryHistoryItem,
    MemoryItem,
    MemoryPatchRequest,
    MemorySearchRequest,
)
from app.core.config import settings
from app.database import repository as repo
from app.database.connection import get_db
from app.memory.manager import memory_manager
from app.memory.retriever import memory_retriever

router = APIRouter(prefix="/memories", tags=["memories"])


def _to_memory_item(mem) -> MemoryItem:
    return MemoryItem(
        id=mem.id,
        user_id=mem.user_id,
        category=mem.category,
        entity=mem.entity,
        memory_key=mem.memory_key,
        memory_value=mem.memory_value,
        memory_text=mem.memory_text,
        source_message_id=mem.source_message_id,
        confidence=mem.confidence,
        status=mem.status,
        created_at=mem.created_at,
        updated_at=mem.updated_at,
    )


@router.get("", response_model=list[MemoryItem])
def list_memories_endpoint(
    category: str | None = Query(default=None),
    status: str | None = Query(default="active"),
    db: Session = Depends(get_db),
):
    """List stored memories for the user."""
    rows = repo.list_memories(db, settings.default_user_id, status=status, category=category)
    return [_to_memory_item(m) for m in rows]


@router.get("/{memory_id}", response_model=MemoryDetailItem)
def get_memory_endpoint(memory_id: str, db: Session = Depends(get_db)):
    """Get a single memory including its update history."""
    mem = repo.get_memory(db, settings.default_user_id, memory_id)
    if mem is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return MemoryDetailItem(
        **_to_memory_item(mem).model_dump(),
        history=[
            MemoryHistoryItem(
                id=h.id,
                old_value=h.old_value,
                new_value=h.new_value,
                changed_at=h.changed_at,
                reason=h.reason,
            )
            for h in mem.history
        ],
    )


@router.patch("/{memory_id}", response_model=MemoryItem)
def patch_memory_endpoint(
    memory_id: str,
    payload: MemoryPatchRequest,
    db: Session = Depends(get_db),
):
    """Edit a memory record and rebuild memory.index."""
    updated = memory_manager.patch_memory(
        db,
        user_id=settings.default_user_id,
        memory_id=memory_id,
        category=payload.category,
        entity=payload.entity,
        memory_key=payload.memory_key,
        memory_value=payload.memory_value,
        memory_text=payload.memory_text,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return _to_memory_item(updated)


@router.delete("/{memory_id}")
def delete_memory_endpoint(memory_id: str, db: Session = Depends(get_db)):
    """Delete a memory from SQLite and rebuild memory.index."""
    deleted = memory_manager.delete_memory(db, user_id=settings.default_user_id, memory_id=memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": True, "id": memory_id}


@router.post("/search")
def search_memories_endpoint(payload: MemorySearchRequest, db: Session = Depends(get_db)):
    """Search memories semantically using memory.index."""
    results = memory_retriever.retrieve(
        db,
        user_id=settings.default_user_id,
        query=payload.query,
        top_k=payload.top_k,
    )
    return {"query": payload.query, "results": [r.to_dict() for r in results]}


@router.post("/rebuild-index")
def rebuild_memory_index_endpoint(db: Session = Depends(get_db)):
    """Rebuild memory.index from all active memories in SQLite."""
    total = memory_manager.rebuild_index(db)
    return {"rebuilt": True, "indexed_vectors": total}
