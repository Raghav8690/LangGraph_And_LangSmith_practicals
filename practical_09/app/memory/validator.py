"""Pydantic validation schemas for memory extraction and conflict resolution (Section 6.4)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.memory.canonical import canonical_key

AllowedCategory = Literal[
    "profile",
    "preference",
    "project",
    "technical",
    "goal",
    "decision",
    "episodic",
]


class ExtractedMemoryCandidate(BaseModel):
    """Single validated memory candidate produced by the LLM extractor."""

    category: AllowedCategory
    entity: str | None = Field(default=None, max_length=120)
    memory_key: str = Field(..., min_length=1, max_length=120)
    memory_value: str = Field(..., min_length=1, max_length=500)
    memory_text: str = Field(..., min_length=3, max_length=800)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    is_tentative: bool = Field(default=False)

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, value: object) -> str:
        return str(value).strip().lower()

    @field_validator("entity", mode="before")
    @classmethod
    def _normalize_entity(cls, value: object) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @field_validator("memory_key", "memory_value", "memory_text", mode="before")
    @classmethod
    def _strip_required(cls, value: object) -> str:
        cleaned = " ".join(str(value).strip().split())
        if not cleaned:
            raise ValueError("Field cannot be empty")
        return cleaned

    @field_validator("memory_key")
    @classmethod
    def _normalize_key(cls, value: str) -> str:
        return canonical_key("", value)


class MemoryExtractionResult(BaseModel):
    """Top-level JSON wrapper returned by the memory extractor."""

    memories: list[ExtractedMemoryCandidate] = Field(default_factory=list)


class ConflictResolutionResult(BaseModel):
    """Conservative conflict resolution decision for updating an existing memory."""

    action: Literal["keep_existing", "no_change", "update"]
    reason: str = Field(default="", max_length=400)


def validate_candidates(raw_payload: dict | MemoryExtractionResult, min_confidence: float = 0.55) -> list[ExtractedMemoryCandidate]:
    """Parse and filter extracted candidates, rejecting malformed or low-value items."""
    if isinstance(raw_payload, MemoryExtractionResult):
        parsed = raw_payload
    else:
        parsed = MemoryExtractionResult.model_validate(raw_payload)
    valid: list[ExtractedMemoryCandidate] = []
    for item in parsed.memories:
        if item.confidence < min_confidence:
            continue
        valid.append(item)
    return valid
