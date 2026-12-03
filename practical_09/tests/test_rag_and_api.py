"""Tests for PDF/DOCX RAG ingestion, dual-index retrieval, LangGraph multi-agent chat, and SSE streaming."""

from __future__ import annotations

import io
import json

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.main import app
from app.services.llm_service import ProviderClient, llm_service
from tests.conftest import make_provider_spec


class _FakeStreamingFallbackPrimary:
    def with_structured_output(self, _schema):
        raise RuntimeError("429 Rate Limit on primary")

    async def ainvoke(self, _messages):
        raise RuntimeError("429 Rate Limit on primary")

    async def astream(self, _messages):
        raise RuntimeError("429 Rate Limit on primary")
        yield  # pragma: no cover


class _FakeWorkingSecondary:
    def with_structured_output(self, schema):
        class _Runner:
            async def ainvoke(self, _messages):
                name = schema.__name__
                if name == "RouteDecision":
                    return schema(use_rag=True, retrieve_memories=True, reason="Document available")
                if name == "MemoryExtractionResult":
                    return schema(memories=[])
                if name == "ConflictResolutionResult":
                    return schema(action="no_change", reason="same")
                return schema()

        return _Runner()

    async def ainvoke(self, messages):
        last = str(messages[-1].content)
        return AIMessage(content=f"Answered via fallback LLM for: {last}")

    async def astream(self, _messages):
        for chunk in ["LangGraph ", "RAG ", "streaming ", "response."]:
            yield AIMessage(content=chunk)


def _make_docx_bytes(text: str) -> bytes:
    doc = DocxDocument()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pdf_bytes(text: str) -> bytes:
    """Create a minimal single-page PDF containing readable text for pypdf."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_data)} >>\nstream\n".encode("latin-1") + stream_data + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode("latin-1"))
    return buf.getvalue()


def test_docx_rag_ingestion_auto_title_and_streaming_fallback(isolated_env, monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "candidates",
        [
            ProviderClient(make_provider_spec("openrouter", "primary-free"), _FakeStreamingFallbackPrimary()),
            ProviderClient(make_provider_spec("groq", "secondary-fast"), _FakeWorkingSecondary()),
        ],
    )
    llm_service.active_index = 0

    client = TestClient(app)

    # 1. Normal chat before uploading any document -> auto-titles from user's first question
    res_chat = client.post(
        "/chat",
        json={"message": "What is the capital of France and can you keep answers brief?"},
    )
    assert res_chat.status_code == 200
    body = res_chat.json()
    assert body["use_rag"] is False
    assert body["provider_used"] == "groq:secondary-fast"
    assert body["title"].startswith("What is the capital of France")
    assert len(body["fallback_events"]) >= 1

    # 2. Upload a Word (.docx) document -> triggers RAG ingestion into rag.index
    docx_bytes = _make_docx_bytes(
        "Project Orion uses a dual FAISS architecture: rag.index stores PDF and Word chunks, "
        "while memory.index stores conversational memories."
    )
    res_upload = client.post(
        "/documents/upload",
        files=[
            (
                "files",
                (
                    "orion_spec.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            )
        ],
    )
    assert res_upload.status_code == 200
    uploaded = res_upload.json()
    assert len(uploaded) == 1
    assert uploaded[0]["chunk_count"] >= 1
    assert isolated_env["rag_store"].total_vectors >= 1

    # 3. Stream chat about the uploaded document -> triggers RAG agent + fallback + SSE tokens
    with client.stream(
        "POST",
        "/chat/stream",
        json={
            "message": "How does Project Orion organize its FAISS indexes?",
            "document_ids": [uploaded[0]["id"]],
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        raw_sse = stream_resp.read().decode("utf-8")

    assert "event: context" in raw_sse
    assert "event: token" in raw_sse
    assert "event: done" in raw_sse
    assert "orion_spec.docx" in raw_sse

    # 3b. RAG is used but no relevant document content -> answer + disclaimer
    res_unrelated = client.post("/chat", json={"message": "What is the capital of France?"})
    assert res_unrelated.status_code == 200
    unrelated = res_unrelated.json()
    assert unrelated["use_rag"] is True
    assert unrelated["rag_grounded"] is False
    assert "not from the uploaded documents" in unrelated["answer"].lower()

    # 3c. Same behavior while streaming (reuse the conversation, no new chat)
    with client.stream(
        "POST",
        "/chat/stream",
        json={
            "message": "Who won the 2018 FIFA World Cup?",
            "conversation_id": unrelated["conversation_id"],
        },
    ) as stream_unrelated:
        assert stream_unrelated.status_code == 200
        raw_unrelated = stream_unrelated.read().decode("utf-8")
    assert "event: context" in raw_unrelated
    assert "not from the uploaded documents" in raw_unrelated.lower()

    # 4. Upload a PDF document as well and verify both PDF & DOCX appear
    pdf_bytes = _make_pdf_bytes("PDF Handbook states all API keys stay inside dot env files.")
    res_pdf = client.post(
        "/documents/upload",
        files=[("files", ("handbook.pdf", pdf_bytes, "application/pdf"))],
    )
    assert res_pdf.status_code == 200
    assert res_pdf.json()[0]["file_type"] == "pdf"
    assert res_pdf.json()[0]["chunk_count"] >= 1

    # 5. Verify conversations list stores the chats titled by first user question
    convs = client.get("/conversations").json()
    assert len(convs) == 3
    titles = {c["title"] for c in convs}
    assert any(t.startswith("How does Project Orion") for t in titles)
