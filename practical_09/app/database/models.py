"""SQLAlchemy ORM models following the Conversational Memory Guide + Document RAG tables."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    """Return a stable UUID4 string."""
    return str(uuid4())


class Base(DeclarativeBase):
    """Declarative base for all SQLite tables."""


class User(Base):
    """Owner of conversations, memories, and uploaded documents (Section 5.1)."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    conversations: Mapped[list["Conversation"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    memories: Mapped[list["Memory"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    documents: Mapped[list["Document"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Conversation(Base):
    """Chat sessions grouped per user (Section 5.2)."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    user: Mapped["User"] = relationship(back_populates="conversations")
    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.created_at"
    )


class Message(Base):
    """Individual messages within a conversation (Section 5.3)."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # 'user' or 'assistant'
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")


class Memory(Base):
    """Extracted, normalized long-term memory records (Section 5.4)."""

    __tablename__ = "memories"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    entity: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    memory_key: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    memory_value: Mapped[str] = mapped_column(Text, nullable=False)
    memory_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_message_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("messages.id", ondelete="SET NULL"), nullable=True
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.8)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    user: Mapped["User"] = relationship(back_populates="memories")
    faiss_mapping: Mapped["FaissIdMap | None"] = relationship(
        back_populates="memory", cascade="all, delete-orphan", uselist=False
    )
    history: Mapped[list["MemoryHistory"]] = relationship(
        back_populates="memory", cascade="all, delete-orphan", order_by="MemoryHistory.changed_at"
    )

    __table_args__ = (
        Index("ix_memories_dedup", "user_id", "category", "entity", "memory_key", "status"),
    )


class FaissIdMap(Base):
    """Maps numeric FAISS vector IDs in memory.index to Memory UUIDs (Section 8.4)."""

    __tablename__ = "faiss_id_map"

    faiss_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    memory_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )

    memory: Mapped["Memory"] = relationship(back_populates="faiss_mapping")


class MemoryHistory(Base):
    """Preserves prior values when a memory is updated (Section 5.5)."""

    __tablename__ = "memory_history"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    memory_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False, index=True
    )
    old_value: Mapped[str] = mapped_column(Text, nullable=False)
    new_value: Mapped[str] = mapped_column(Text, nullable=False)
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    memory: Mapped["Memory"] = relationship(back_populates="history")


class Document(Base):
    """Uploaded PDF or Word documents for the RAG pipeline."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)  # 'pdf' or 'docx'
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    user: Mapped["User"] = relationship(back_populates="documents")
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", order_by="DocumentChunk.chunk_index"
    )


class DocumentChunk(Base):
    """Chunked text segments extracted from uploaded documents."""

    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    document: Mapped["Document"] = relationship(back_populates="chunks")
    faiss_mapping: Mapped["RagFaissIdMap | None"] = relationship(
        back_populates="chunk", cascade="all, delete-orphan", uselist=False
    )


class RagFaissIdMap(Base):
    """Maps numeric FAISS vector IDs in rag.index to DocumentChunk UUIDs."""

    __tablename__ = "rag_faiss_id_map"

    faiss_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chunk_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("document_chunks.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )

    chunk: Mapped["DocumentChunk"] = relationship(back_populates="faiss_mapping")
