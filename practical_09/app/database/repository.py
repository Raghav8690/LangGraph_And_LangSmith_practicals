"""Database repository operations using SQLAlchemy ORM."""

from __future__ import annotations

import json
from typing import Iterable

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.connection import engine
from app.memory.canonical import (
    canonical_category,
    canonical_entity,
    canonical_key,
    identity_ignores_entity,
)
from app.database.models import (
    Base,
    Conversation,
    Document,
    DocumentChunk,
    FaissIdMap,
    Memory,
    MemoryHistory,
    Message,
    RagFaissIdMap,
    User,
    utc_now,
)


def init_db() -> None:
    """Create all SQLite tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def ensure_default_user(db: Session, user_id: str | None = None) -> User:
    """Ensure the single-user default account exists (no auth mode)."""
    uid = user_id or settings.default_user_id
    user = db.get(User, uid)
    if user is None:
        user = User(id=uid)
        db.add(user)
        db.commit()
        db.refresh(user)
    return user


def derive_chat_title(first_question: str, max_len: int = 64) -> str:
    """Generate a clean chat title from the user's first question."""
    cleaned = " ".join(first_question.strip().split())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    trimmed = cleaned[: max_len - 1].rsplit(" ", 1)[0]
    return (trimmed or cleaned[: max_len - 1]) + "…"


# ---------------------------------------------------------------------------
# Conversations & Messages
# ---------------------------------------------------------------------------


def get_or_create_conversation(
    db: Session,
    user_id: str,
    conversation_id: str | None = None,
    first_question: str | None = None,
) -> Conversation:
    """Load an existing conversation for user_id or create a new one."""
    ensure_default_user(db, user_id)
    if conversation_id:
        conv = db.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
        )
        if conv is not None:
            if not conv.title and first_question:
                conv.title = derive_chat_title(first_question)
            return conv

    title = derive_chat_title(first_question) if first_question else None
    conv = Conversation(user_id=user_id, title=title)
    db.add(conv)
    db.flush()
    return conv


def list_conversations(db: Session, user_id: str) -> list[dict]:
    """Return user's conversations ordered by most recent activity."""
    rows = db.scalars(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc())
    ).all()
    result = []
    for conv in rows:
        count = db.scalar(
            select(func.count(Message.id)).where(Message.conversation_id == conv.id)
        ) or 0
        result.append(
            {
                "id": conv.id,
                "user_id": conv.user_id,
                "title": conv.title or "New Chat",
                "message_count": count,
                "created_at": conv.created_at,
                "updated_at": conv.updated_at,
            }
        )
    return result


def get_conversation_messages(
    db: Session,
    user_id: str,
    conversation_id: str,
    limit: int | None = None,
) -> list[Message]:
    """Load ordered messages for a conversation owned by user_id."""
    conv = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    if conv is None:
        return []
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
    )
    messages = list(db.scalars(stmt).all())
    if limit is not None and len(messages) > limit:
        return messages[-limit:]
    return messages


def add_message(
    db: Session,
    conversation: Conversation,
    role: str,
    content: str,
    metadata: dict | None = None,
) -> Message:
    """Persist a user or assistant message and update conversation timestamp/title."""
    if role == "user" and not conversation.title:
        conversation.title = derive_chat_title(content)
    conversation.updated_at = utc_now()
    msg = Message(
        conversation_id=conversation.id,
        role=role,
        content=content,
        metadata_json=json.dumps(metadata) if metadata else None,
    )
    db.add(msg)
    db.flush()
    return msg


def delete_conversation(db: Session, user_id: str, conversation_id: str) -> bool:
    """Delete a conversation and its messages."""
    conv = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    if conv is None:
        return False
    db.delete(conv)
    db.flush()
    return True


# ---------------------------------------------------------------------------
# Long-Term Memories & FAISS Mapping
# ---------------------------------------------------------------------------


def find_active_memory_by_key(
    db: Session,
    user_id: str,
    category: str,
    entity: str | None,
    memory_key: str,
) -> Memory | None:
    """Lookup an active memory using canonical identity (Section 7.2).

    The LLM extractor may spell the same fact differently across turns
    (``name`` vs ``user_name``, entity ``None`` vs ``"user"``), so both stored
    rows and the incoming candidate are canonicalised before comparison.  For
    user-centric categories the entity is ignored entirely.
    """
    canon_category = canonical_category(category)
    canon_key = canonical_key(category, memory_key)
    canon_entity = canonical_entity(category, entity)
    ignore_entity = identity_ignores_entity(category)

    stmt = (
        select(Memory)
        .where(
            Memory.user_id == user_id,
            func.lower(Memory.category) == canon_category,
            Memory.status == "active",
        )
        .order_by(Memory.updated_at.desc())
    )
    candidates = db.scalars(stmt).all()

    fallback: Memory | None = None
    for mem in candidates:
        if canonical_key(mem.category, mem.memory_key) != canon_key:
            continue
        existing_entity = canonical_entity(mem.category, mem.entity)
        if existing_entity == canon_entity:
            return mem
        if ignore_entity and fallback is None:
            fallback = mem
    return fallback


def create_memory_with_faiss_id(
    db: Session,
    *,
    user_id: str,
    category: str,
    entity: str | None,
    memory_key: str,
    memory_value: str,
    memory_text: str,
    source_message_id: str | None,
    confidence: float,
) -> tuple[Memory, int]:
    """Insert a Memory row and allocate its FaissIdMap integer ID."""
    mem = Memory(
        user_id=user_id,
        category=category,
        entity=entity,
        memory_key=memory_key,
        memory_value=memory_value,
        memory_text=memory_text,
        source_message_id=source_message_id,
        confidence=confidence,
        status="active",
    )
    db.add(mem)
    db.flush()

    mapping = FaissIdMap(memory_id=mem.id)
    db.add(mapping)
    db.flush()
    return mem, mapping.faiss_id


def update_memory_record(
    db: Session,
    memory: Memory,
    *,
    memory_value: str | None = None,
    memory_text: str | None = None,
    category: str | None = None,
    entity: str | None = None,
    memory_key: str | None = None,
    confidence: float | None = None,
    reason: str | None = None,
) -> Memory:
    """Update an existing memory record and append a MemoryHistory audit entry."""
    old_value = memory.memory_value
    if category is not None:
        memory.category = category
    if entity is not None:
        memory.entity = entity
    if memory_key is not None:
        memory.memory_key = memory_key
    if memory_value is not None:
        memory.memory_value = memory_value
    if memory_text is not None:
        memory.memory_text = memory_text
    if confidence is not None:
        memory.confidence = confidence
    memory.updated_at = utc_now()

    if memory_value is not None and memory_value != old_value:
        db.add(
            MemoryHistory(
                memory_id=memory.id,
                old_value=old_value,
                new_value=memory_value,
                reason=reason,
            )
        )
    db.flush()
    return memory


def list_memories(
    db: Session,
    user_id: str,
    *,
    status: str | None = "active",
    category: str | None = None,
) -> list[Memory]:
    """List memories for a user."""
    stmt = select(Memory).where(Memory.user_id == user_id)
    if status:
        stmt = stmt.where(Memory.status == status)
    if category:
        stmt = stmt.where(Memory.category == category)
    stmt = stmt.order_by(Memory.updated_at.desc())
    return list(db.scalars(stmt).all())


def get_memory(db: Session, user_id: str, memory_id: str) -> Memory | None:
    """Fetch a single memory scoped to user_id."""
    return db.scalar(
        select(Memory).where(Memory.id == memory_id, Memory.user_id == user_id)
    )


def delete_memory_record(db: Session, user_id: str, memory_id: str) -> bool:
    """Delete memory from SQLite and return True if found and deleted."""
    mem = get_memory(db, user_id, memory_id)
    if mem is None:
        return False
    db.delete(mem)
    db.flush()
    return True


def get_memories_by_faiss_ids(
    db: Session,
    user_id: str,
    faiss_ids: Iterable[int],
    active_only: bool = True,
) -> list[Memory]:
    """Resolve FAISS integer IDs -> memory UUIDs -> Memory records preserving FAISS rank order."""
    id_list = [int(fid) for fid in faiss_ids if int(fid) != -1]
    if not id_list:
        return []
    mappings = db.scalars(
        select(FaissIdMap).where(FaissIdMap.faiss_id.in_(id_list))
    ).all()
    fid_to_mid = {m.faiss_id: m.memory_id for m in mappings}
    ordered_mids = [fid_to_mid[fid] for fid in id_list if fid in fid_to_mid]
    if not ordered_mids:
        return []

    stmt = select(Memory).where(Memory.id.in_(ordered_mids), Memory.user_id == user_id)
    if active_only:
        stmt = stmt.where(Memory.status == "active")
    memories = {m.id: m for m in db.scalars(stmt).all()}
    return [memories[mid] for mid in ordered_mids if mid in memories]


def rebuild_memory_faiss_mappings(db: Session) -> list[tuple[int, str]]:
    """Reset FaissIdMap for all active memories and return (faiss_id, memory_text) pairs."""
    db.execute(delete(FaissIdMap))
    db.flush()
    active_memories = db.scalars(
        select(Memory).where(Memory.status == "active").order_by(Memory.created_at.asc())
    ).all()
    pairs: list[tuple[int, str]] = []
    for mem in active_memories:
        mapping = FaissIdMap(memory_id=mem.id)
        db.add(mapping)
        db.flush()
        pairs.append((mapping.faiss_id, mem.memory_text))
    return pairs


# ---------------------------------------------------------------------------
# RAG Documents, Chunks & FAISS Mapping
# ---------------------------------------------------------------------------


def create_document_with_chunks(
    db: Session,
    *,
    user_id: str,
    filename: str,
    file_type: str,
    file_path: str,
    chunks: list[dict],
) -> tuple[Document, list[tuple[int, str]]]:
    """Persist Document, DocumentChunks, and RagFaissIdMap entries."""
    ensure_default_user(db, user_id)
    doc = Document(
        user_id=user_id,
        filename=filename,
        file_type=file_type,
        file_path=file_path,
        chunk_count=len(chunks),
    )
    db.add(doc)
    db.flush()

    faiss_pairs: list[tuple[int, str]] = []
    for item in chunks:
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=item["chunk_index"],
            page_number=item.get("page_number"),
            content=item["content"],
        )
        db.add(chunk)
        db.flush()

        mapping = RagFaissIdMap(chunk_id=chunk.id)
        db.add(mapping)
        db.flush()
        faiss_pairs.append((mapping.faiss_id, chunk.content))

    return doc, faiss_pairs


def list_documents(db: Session, user_id: str) -> list[Document]:
    """List uploaded documents for a user."""
    return list(
        db.scalars(
            select(Document)
            .where(Document.user_id == user_id)
            .order_by(Document.created_at.desc())
        ).all()
    )


def get_document(db: Session, user_id: str, document_id: str) -> Document | None:
    """Fetch a single uploaded document scoped to user_id."""
    return db.scalar(
        select(Document).where(Document.id == document_id, Document.user_id == user_id)
    )


def delete_document(db: Session, user_id: str, document_id: str) -> Document | None:
    """Delete a document (cascades chunks and RagFaissIdMap) and return it."""
    doc = get_document(db, user_id, document_id)
    if doc is None:
        return None
    db.delete(doc)
    db.flush()
    return doc


def get_chunks_by_faiss_ids(
    db: Session,
    user_id: str,
    faiss_ids: Iterable[int],
    document_ids: list[str] | None = None,
) -> list[dict]:
    """Resolve RAG FAISS IDs to chunk + parent document metadata in rank order."""
    id_list = [int(fid) for fid in faiss_ids if int(fid) != -1]
    if not id_list:
        return []
    mappings = db.scalars(
        select(RagFaissIdMap).where(RagFaissIdMap.faiss_id.in_(id_list))
    ).all()
    fid_to_cid = {m.faiss_id: m.chunk_id for m in mappings}
    ordered_cids = [fid_to_cid[fid] for fid in id_list if fid in fid_to_cid]
    if not ordered_cids:
        return []

    stmt = (
        select(DocumentChunk, Document)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(DocumentChunk.id.in_(ordered_cids), Document.user_id == user_id)
    )
    if document_ids:
        stmt = stmt.where(Document.id.in_(document_ids))

    rows = db.execute(stmt).all()
    by_cid = {
        chunk.id: {
            "chunk_id": chunk.id,
            "document_id": doc.id,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.page_number,
            "content": chunk.content,
        }
        for chunk, doc in rows
    }
    return [by_cid[cid] for cid in ordered_cids if cid in by_cid]


def rebuild_rag_faiss_mappings(db: Session) -> list[tuple[int, str]]:
    """Reset RagFaissIdMap for all existing document chunks and return (faiss_id, content) pairs."""
    db.execute(delete(RagFaissIdMap))
    db.flush()
    chunks = db.scalars(
        select(DocumentChunk).order_by(DocumentChunk.created_at.asc(), DocumentChunk.chunk_index.asc())
    ).all()
    pairs: list[tuple[int, str]] = []
    for chunk in chunks:
        mapping = RagFaissIdMap(chunk_id=chunk.id)
        db.add(mapping)
        db.flush()
        pairs.append((mapping.faiss_id, chunk.content))
    return pairs
