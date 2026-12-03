"""Pydantic request and response models for FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.memory.validator import AllowedCategory


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=12000)
    conversation_id: str | None = None
    document_ids: list[str] = Field(default_factory=list)
    image_ids: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    conversation_id: str
    title: str
    user_message_id: str
    assistant_message_id: str
    answer: str
    use_rag: bool
    rag_grounded: bool = False
    route_reason: str
    provider_used: str | None = None
    fallback_events: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_memories: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    saved_memories: list[dict[str, Any]] = Field(default_factory=list)
    updated_memories: list[dict[str, Any]] = Field(default_factory=list)
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)
    ocr_images: list[dict[str, Any]] = Field(default_factory=list)
    ocr_chars: int = 0


class ConversationSummary(BaseModel):
    id: str
    user_id: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class MessageItem(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    metadata: dict[str, Any] | None = None
    created_at: datetime


class MemoryItem(BaseModel):
    id: str
    user_id: str
    category: str
    entity: str | None
    memory_key: str
    memory_value: str
    memory_text: str
    source_message_id: str | None
    confidence: float
    status: str
    created_at: datetime
    updated_at: datetime


class MemoryHistoryItem(BaseModel):
    id: str
    old_value: str
    new_value: str
    changed_at: datetime
    reason: str | None


class MemoryDetailItem(MemoryItem):
    history: list[MemoryHistoryItem] = Field(default_factory=list)


class MemoryPatchRequest(BaseModel):
    category: AllowedCategory | None = None
    entity: str | None = Field(default=None, max_length=120)
    memory_key: str | None = Field(default=None, min_length=1, max_length=120)
    memory_value: str | None = Field(default=None, min_length=1, max_length=500)
    memory_text: str | None = Field(default=None, min_length=3, max_length=800)


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class DocumentItem(BaseModel):
    id: str
    filename: str
    file_type: str
    chunk_count: int
    created_at: datetime


class OcrImageResult(BaseModel):
    id: str
    filename: str
    text: str
    lang: str
    line_count: int
    width: int
    height: int
    duration_ms: int
    size_bytes: int
    char_count: int


class OcrResponse(BaseModel):
    images: list[OcrImageResult] = Field(default_factory=list)
    total_chars: int = 0


class LlmModelItem(BaseModel):
    label: str
    provider: str
    model: str
    active: bool = False
    preferred: bool = False


class LlmStatus(BaseModel):
    configured_count: int
    providers: list[str] = Field(default_factory=list)
    active_provider: str | None = None
    preferred_provider: str | None = None
    models: list[LlmModelItem] = Field(default_factory=list)


class LlmPreferenceRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=200)
