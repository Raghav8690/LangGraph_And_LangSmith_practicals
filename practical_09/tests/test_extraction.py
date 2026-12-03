"""Tests for memory Pydantic validation, extraction, and 4-LLM fallback."""

from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from app.memory.extractor import extract_memories_from_turn
from app.memory.validator import ExtractedMemoryCandidate, MemoryExtractionResult, validate_candidates
from app.services.llm_service import FallbackLLMService, ProviderClient
from tests.conftest import make_provider_spec


def test_pydantic_validation_rejects_bad_candidates():
    with pytest.raises(ValidationError):
        ExtractedMemoryCandidate(
            category="invalid_cat",
            memory_key="k",
            memory_value="v",
            memory_text="Valid text",
            confidence=0.9,
        )

    with pytest.raises(ValidationError):
        ExtractedMemoryCandidate(
            category="technical",
            memory_key="   ",
            memory_value="FastAPI",
            memory_text="Uses FastAPI",
            confidence=0.9,
        )

    low_conf = validate_candidates(
        {
            "memories": [
                {
                    "category": "technical",
                    "entity": "LocalLens",
                    "memory_key": "backend",
                    "memory_value": "FastAPI",
                    "memory_text": "LocalLens uses FastAPI for its backend.",
                    "confidence": 0.95,
                },
                {
                    "category": "episodic",
                    "entity": None,
                    "memory_key": "small_talk",
                    "memory_value": "said hello",
                    "memory_text": "User said hello.",
                    "confidence": 0.2,
                },
            ]
        }
    )
    assert len(low_conf) == 1
    assert low_conf[0].memory_value == "FastAPI"


class _FakeRateLimitClient:
    def with_structured_output(self, _schema):
        raise RuntimeError("429 Too Many Requests: rate limit exceeded")

    async def ainvoke(self, _messages):
        raise RuntimeError("429 Too Many Requests: rate limit exceeded")


class _FakeTimeoutClient:
    def with_structured_output(self, _schema):
        raise TimeoutError("Request timed out")

    async def ainvoke(self, _messages):
        raise TimeoutError("Request timed out")


class _FakeBrokenJsonClient:
    def with_structured_output(self, _schema):
        raise ValueError("structured output unsupported")

    async def ainvoke(self, _messages):
        return AIMessage(content="not valid json at all")


class _FakeWorkingExtractionClient:
    def with_structured_output(self, _schema):
        class _Runner:
            async def ainvoke(self, _messages):
                return MemoryExtractionResult(
                    memories=[
                        ExtractedMemoryCandidate(
                            category="project",
                            entity="LocalLens",
                            memory_key="backend",
                            memory_value="FastAPI",
                            memory_text="LocalLens uses FastAPI for its backend.",
                            confidence=0.98,
                        )
                    ]
                )

        return _Runner()


def test_extraction_falls_back_across_four_llms():
    service = FallbackLLMService(specs=[], timeout_seconds=5.0)
    service.set_candidates(
        [
            ProviderClient(make_provider_spec("openrouter", "m1"), _FakeRateLimitClient()),
            ProviderClient(make_provider_spec("groq", "m2"), _FakeTimeoutClient()),
            ProviderClient(make_provider_spec("gemini", "m3"), _FakeBrokenJsonClient()),
            ProviderClient(make_provider_spec("openai", "gpt-4o-mini"), _FakeWorkingExtractionClient()),
        ]
    )

    candidates, provider = asyncio.run(
        extract_memories_from_turn(
            "I am building LocalLens using FastAPI for the backend.",
            llm=service,
        )
    )
    assert provider == "openai:gpt-4o-mini"
    assert len(candidates) == 1
    assert candidates[0].entity == "LocalLens"
    assert candidates[0].memory_key == "backend"
    assert len(service.recent_fallbacks) == 3
