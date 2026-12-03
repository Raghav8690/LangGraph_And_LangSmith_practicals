"""Tests for OCR context extraction, long-text map-reduce, and OCR prompt assembly."""

from __future__ import annotations

import asyncio

from app.graphs.ocr_graph import (
    build_ocr_prompt_node,
    ocr_context_agent_node,
)
from app.services.llm_service import llm_service
from app.services.ocr_store import ocr_store


def _put(text: str, filename: str = "scan.png") -> str:
    return ocr_store.put(
        filename=filename,
        text=text,
        lang="en-US",
        line_count=text.count("\n") + 1,
        width=100,
        height=100,
        duration_ms=5,
        size_bytes=len(text),
    ).id


def test_ocr_context_agent_returns_short_text_without_summarizing():
    image_id = _put("Invoice Total: 12,345 USD\nDue date: 2026-01-15")
    try:
        out = asyncio.run(
            ocr_context_agent_node(
                {"image_ids": [image_id], "user_message": "What is the total?"}
            )
        )
    finally:
        ocr_store.delete(image_id)

    assert out["ocr_summarized"] is False
    assert "12,345 USD" in out["ocr_context"]
    assert out["ocr_images"][0]["filename"] == "scan.png"
    assert out["ocr_chars"] > 0
    assert out["agent_trace"][0]["agent"] == "ocr_context_agent"


def test_ocr_context_agent_map_reduces_long_text(monkeypatch):
    calls: list[str] = []

    async def fake_agenerate(messages, preferred_label=None):
        calls.append(str(messages[-1].content))
        return "Digest: total is 12,345 USD.", "fake:model", []

    monkeypatch.setattr(llm_service, "agenerate", fake_agenerate)

    long_text = "Invoice line item description and amount.\n" * 400
    image_id = _put(long_text)
    try:
        out = asyncio.run(
            ocr_context_agent_node(
                {"image_ids": [image_id], "user_message": "Summarize the invoice"}
            )
        )
    finally:
        ocr_store.delete(image_id)

    assert out["ocr_summarized"] is True
    assert out["ocr_context"] == "Digest: total is 12,345 USD."
    assert calls, "expected at least one summarization call"


def test_ocr_context_agent_handles_missing_ids():
    out = asyncio.run(
        ocr_context_agent_node({"image_ids": ["missing-id"], "user_message": "hi"})
    )
    assert out["ocr_images"] == []
    assert out["ocr_context"] == ""
    assert out["agent_trace"][0]["missing_images"] == 1


def test_build_ocr_prompt_includes_ocr_context_and_instructions():
    out = build_ocr_prompt_node(
        {
            "user_message": "What is the total?",
            "history": [],
            "retrieved_memories": [],
            "ocr_context": "Invoice Total: 12,345 USD",
            "ocr_images": [{"filename": "scan.png", "line_count": 1, "char_count": 25}],
            "ocr_summarized": False,
        }
    )
    system_text = out["prompt_messages"][0].content
    assert "IMAGE OCR CONTEXT" in system_text
    assert "12,345 USD" in system_text
    assert "Answer primarily from that OCR text" in system_text
    assert out["prompt_messages"][-1].content == "What is the total?"


def test_build_ocr_prompt_notes_empty_ocr():
    out = build_ocr_prompt_node(
        {
            "user_message": "read this",
            "history": [],
            "retrieved_memories": [],
            "ocr_context": "",
            "ocr_images": [{"filename": "blank.png", "line_count": 0, "char_count": 0}],
            "ocr_summarized": False,
        }
    )
    system_text = out["prompt_messages"][0].content
    assert "No readable text was recognized" in system_text
    assert "no readable text was recognized" in system_text.lower()
