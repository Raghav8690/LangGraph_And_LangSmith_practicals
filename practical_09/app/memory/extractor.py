"""LLM-powered conversational memory extractor with Pydantic validation (Section 6)."""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.prompts import MEMORY_EXTRACTION_PROMPT
from app.memory.validator import (
    ExtractedMemoryCandidate,
    MemoryExtractionResult,
    validate_candidates,
)
from app.services.llm_service import FallbackLLMService, llm_service

logger = logging.getLogger(__name__)


async def extract_memories_from_turn(
    user_message: str,
    recent_context: list[dict[str, str]] | None = None,
    llm: FallbackLLMService | None = None,
    existing_memories: list[str] | None = None,
) -> tuple[list[ExtractedMemoryCandidate], str | None]:
    """Extract and validate candidate long-term memories from a user message.

    Returns (validated_candidates, provider_used). Never raises on malformed LLM
    output; logs and returns an empty list so chat flow stays resilient.
    """
    text = user_message.strip()
    if not text or len(text) < 4:
        return [], None

    context_lines: list[str] = []
    if recent_context:
        for item in recent_context[-4:]:
            role = item.get("role", "user").upper()
            content = item.get("content", "").strip()
            if content:
                context_lines.append(f"{role}: {content}")

    prompt_parts = []
    if existing_memories:
        prompt_parts.append(
            "EXISTING KNOWN MEMORIES (reuse the exact identity when updating):\n"
            + "\n".join(existing_memories)
        )
    if context_lines:
        prompt_parts.append("RECENT CONTEXT:\n" + "\n".join(context_lines))
    prompt_parts.append(f"NEW USER MESSAGE:\n{text}")

    service = llm or llm_service
    try:
        result, provider_used, _ = await service.ainvoke_structured(
            [
                SystemMessage(content=MEMORY_EXTRACTION_PROMPT),
                HumanMessage(content="\n\n".join(prompt_parts)),
            ],
            MemoryExtractionResult,
        )
        candidates = validate_candidates(result)
        return candidates, provider_used
    except Exception as exc:
        logger.warning("Memory extraction skipped due to error: %s", exc)
        return [], None
